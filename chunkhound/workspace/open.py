"""Open one catalog repository without taking a second DuckDB connection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from chunkhound.workspace.catalog import (
    CATALOG_FILENAME,
    CatalogRepo,
    WorkspaceCatalog,
    configured_database_file,
    invocation_directory,
    load_catalog,
)

_CREATE_TOLERANCE = 0.001
_HANDSHAKE_TIMEOUT = 5.0
_CALL_TIMEOUT = 60.0
_OWNER_PAGE = 100

AccessMode = Literal["forward", "in_process", "skip"]


class OwnerSearchError(RuntimeError):
    """The daemon that holds a database did not return a result page."""


class FederationError(RuntimeError):
    """Every requested repository was skipped or excluded."""

    def __init__(self, failures: list[RepoFailure]) -> None:
        self.failures = failures
        super().__init__(format_failures(failures))


@dataclass(frozen=True)
class RepoFailure:
    """One repository that did not contribute rows."""

    id: str
    reason: str
    detail: str | None = None


def format_failures(failures: list[RepoFailure]) -> str:
    parts: list[str] = []
    for failure in failures:
        if failure.detail:
            parts.append(f"{failure.id}: {failure.reason}: {failure.detail}")
        else:
            parts.append(f"{failure.id}: {failure.reason}")
    return "; ".join(parts)


@dataclass
class OpenedRepository:
    """A repository that can be searched, either here or through its owner."""

    repo: CatalogRepo
    provider: Any
    lease: Any
    owns_provider: bool
    owner: dict[str, Any] | None
    open_ms: float

    def close(self) -> None:
        """Disconnect before dropping the shared lease so an installer can proceed."""
        if self.owns_provider and self.provider is not None:
            try:
                self.provider.disconnect()
            finally:
                _close_lease(self.lease)
                self.lease = None
                self.provider = None
            return
        _close_lease(self.lease)
        self.lease = None


@dataclass(frozen=True)
class Access:
    mode: AccessMode
    lock: dict[str, Any] | None = None
    failure: RepoFailure | None = None


@dataclass(frozen=True)
class LocalDatabaseAction:
    """Whether this command should open a database before federation."""

    kind: Literal["no_catalog", "skip_absent", "skip_owner", "open"]
    catalog: WorkspaceCatalog | None


def _numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _paths_equal(left: object, right: Path) -> bool:
    if not isinstance(left, str) or not left.strip():
        return False
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return False


def _database_present(repo: CatalogRepo) -> bool:
    path = repo.db_path
    if repo.provider == "lancedb":
        return path.exists()
    return path.is_file()


def _failure(repo: CatalogRepo, reason: str, detail: str | None = None) -> RepoFailure:
    return RepoFailure(repo.id, reason, detail)


async def repository_access(repo: CatalogRepo) -> Access:
    """Decide forward, in-process, or skip. Does not open the database."""
    from chunkhound.daemon.discovery import DaemonDiscovery
    from chunkhound.daemon.process import pid_alive, process_create_time

    lock = DaemonDiscovery(repo.root).read_lock()
    if not isinstance(lock, dict):
        return Access("in_process")

    pid = lock.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int):
        return Access("in_process")
    if not pid_alive(pid):
        return Access("in_process")

    recorded = lock.get("process_started_at")
    live = process_create_time(pid)
    if not _numeric(recorded) or live is None:
        return _unverified_or_lance(repo)
    if abs(float(recorded) - float(live)) > _CREATE_TOLERANCE:
        return Access("in_process")

    if not _paths_equal(lock.get("db_path"), repo.db_path):
        return _unverified_or_lance(repo)

    if _nested_blocks_forward(repo, lock):
        return Access("skip", failure=_failure(repo, "nested_catalog"))

    if not await _ping_lock(lock):
        if repo.provider == "duckdb":
            return Access("skip", failure=_failure(repo, "ping_failed"))
        return Access("in_process")
    return Access("forward", lock=lock)


def _unverified_or_lance(repo: CatalogRepo) -> Access:
    if repo.provider == "duckdb":
        return Access("skip", failure=_failure(repo, "unverified_owner"))
    return Access("in_process")


def _nested_blocks_forward(repo: CatalogRepo, lock: dict[str, Any]) -> bool:
    """A catalog beside this root must not widen a forwarded read.

    The daemon whose project directory is this root, and whose lock names
    this database, already owns the file. That catalog is not nested.
    """
    if not (repo.root / CATALOG_FILENAME).is_file():
        return False
    return not (
        _paths_equal(lock.get("project_dir"), repo.root)
        and _paths_equal(lock.get("db_path"), repo.db_path)
    )


async def _ping_lock(lock: dict[str, Any]) -> bool:
    socket = lock.get("socket_path")
    if not isinstance(socket, str) or not socket:
        return False
    from chunkhound.daemon.ipc import authenticated_ping

    token = lock.get("auth_token")
    auth = token if isinstance(token, str) else None
    return await authenticated_ping(socket, auth, timeout=2.0)


async def open_repository(
    repo: CatalogRepo,
    already_open: Any | None = None,
) -> OpenedRepository | RepoFailure:
    """Open ``repo`` in-process or return the lock of the daemon that holds it."""
    import time

    started = time.perf_counter()
    if already_open is not None and _same_database(already_open, repo):
        return OpenedRepository(
            repo=repo,
            provider=already_open,
            lease=None,
            owns_provider=False,
            owner=None,
            open_ms=(time.perf_counter() - started) * 1000,
        )

    access = await repository_access(repo)
    if access.mode == "skip":
        assert access.failure is not None
        return access.failure
    if access.mode == "forward":
        return OpenedRepository(
            repo=repo,
            provider=None,
            lease=None,
            owns_provider=False,
            owner=access.lock,
            open_ms=(time.perf_counter() - started) * 1000,
        )

    if not _database_present(repo):
        return _failure(repo, "search_failed", "database not found")

    lease, lease_failure = _acquire_lease(repo)
    if lease_failure is not None:
        return lease_failure
    try:
        provider = _connect_provider(repo)
    except Exception as exc:
        _close_lease(lease)
        return _classify_connect_error(repo, exc)
    return OpenedRepository(
        repo=repo,
        provider=provider,
        lease=lease,
        owns_provider=True,
        owner=None,
        open_ms=(time.perf_counter() - started) * 1000,
    )


def _same_database(provider: Any, repo: CatalogRepo) -> bool:
    raw = getattr(provider, "db_path", None)
    if raw is None:
        return False
    return _paths_equal(str(raw), repo.db_path)


def _acquire_lease(repo: CatalogRepo) -> tuple[Any, RepoFailure | None]:
    try:
        import chunkhound_native
    except ImportError:
        return None, _failure(repo, "search_failed", "database lease unavailable")
    acquire = getattr(chunkhound_native, "acquire_database_lease", None)
    if acquire is None:
        return None, _failure(repo, "search_failed", "database lease unavailable")
    try:
        return acquire(str(repo.db_path)), None
    except Exception as exc:
        reason = _lease_reason(chunkhound_native, exc)
        if reason is None:
            return None, _failure(repo, "search_failed", str(exc))
        return None, _failure(repo, reason, str(exc))


def _lease_reason(native: Any, exc: BaseException) -> str | None:
    mapping = (
        ("DatabaseBusyError", "busy"),
        ("DatabaseInterruptedError", "interrupted"),
        ("DatabaseFilesystemError", "filesystem"),
        ("DatabaseLayoutError", "layout"),
    )
    for class_name, reason in mapping:
        error_type = getattr(native, class_name, None)
        if error_type is not None and isinstance(exc, error_type):
            return reason
    return None


def _close_lease(lease: Any) -> None:
    if lease is None:
        return
    close = getattr(lease, "close", None)
    if close is not None:
        close()


def _connect_provider(repo: CatalogRepo) -> Any:
    from chunkhound.core.config.database_config import DatabaseConfig

    config = DatabaseConfig(
        path=repo.db_path.parent,
        provider=repo.provider,
        read_only=repo.provider == "duckdb",
    )
    if repo.provider == "duckdb":
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider

        provider: Any = DuckDBProvider(repo.db_path, repo.root, config=config)
    else:
        from chunkhound.providers.database.lancedb_provider import LanceDBProvider

        provider = LanceDBProvider(repo.db_path, repo.root, config=config)
    # Registering a sibling replaces the process-wide database provider.
    provider._chunkhound_skip_shared_instances = True
    provider.connect()
    return provider


def _classify_connect_error(repo: CatalogRepo, exc: BaseException) -> RepoFailure:
    from chunkhound.providers.database.duckdb.connection_manager import (
        DuckDBConnectionManager,
    )
    from chunkhound.providers.database.duckdb_provider import (
        DuckDBIndexedRootMismatchError,
    )
    from chunkhound.providers.database.serial_executor import (
        DatabaseTemporarilyUnavailableError,
    )

    if isinstance(exc, DuckDBIndexedRootMismatchError):
        return _failure(repo, "root_mismatch", str(exc))
    if isinstance(exc, DatabaseTemporarilyUnavailableError):
        return _failure(repo, "busy", str(exc))
    message = str(exc)
    if isinstance(exc, RuntimeError) and "Indexed-root sidecar" in message:
        return _failure(repo, "root_mismatch", message)
    if DuckDBConnectionManager._is_db_held_error(message):
        # Held means another process owns the file. Do not recover its WAL.
        logger.info("{} skipped held: {}", type(exc).__name__, repo.id)
        return _failure(repo, "held", message)
    return _failure(repo, "search_failed", message)


async def classify_cli_database(config: Any) -> LocalDatabaseAction:
    """Choose the local-database preamble before any mkdir.

    A live lock that names the focus file is not opened here: a verified
    owner, a failed ping, or an unverified lock whose db_path is that file.
    """
    catalog = load_catalog(invocation_directory(config, None))
    if catalog is None:
        return LocalDatabaseAction("no_catalog", None)

    database = getattr(config, "database", None)
    db_file: Path | None = None
    if database is not None:
        raw_path = getattr(database, "path", None)
        provider_name = str(getattr(database, "provider", None) or "duckdb")
        located = configured_database_file(
            Path(raw_path) if raw_path is not None else None,
            provider_name,
        )
        db_file = located
    exists = db_file is not None and db_file.exists()
    if catalog.focus is None and not exists:
        return LocalDatabaseAction("skip_absent", catalog)
    focus = catalog.focus
    if (
        exists
        and focus is not None
        and db_file is not None
        and _paths_equal(str(db_file), focus.db_path)
    ):
        access = await repository_access(focus)
        reason = access.failure.reason if access.failure is not None else ""
        names_focus = False
        if reason == "unverified_owner":
            from chunkhound.daemon.discovery import DaemonDiscovery

            lock = DaemonDiscovery(focus.root).read_lock()
            names_focus = isinstance(lock, dict) and _paths_equal(
                lock.get("db_path"), focus.db_path
            )
        if access.mode == "forward" or reason == "ping_failed" or names_focus:
            return LocalDatabaseAction("skip_owner", catalog)
    return LocalDatabaseAction("open", catalog)


async def owner_search(
    lock: dict[str, Any],
    *,
    query: str,
    search_type: str,
    page_size: int,
    offset: int,
    path_filter: str | None,
    strategy: str | None,
    merge: bool,
    time_limit: float | None = None,
    result_limit: int | None = None,
) -> dict[str, Any]:
    """One private search against the daemon that holds ``lock``."""
    import asyncio

    from chunkhound.daemon.ipc import create_client

    socket = lock.get("socket_path")
    if not isinstance(socket, str) or not socket:
        raise OwnerSearchError("missing socket")
    reader, writer = await asyncio.wait_for(
        create_client(socket), timeout=_HANDSHAKE_TIMEOUT
    )
    try:
        await _register(reader, writer, lock)
        await _initialize_session(reader, writer)
        payload = await _call_search(
            reader,
            writer,
            query=query,
            search_type=search_type,
            page_size=page_size,
            offset=offset,
            path_filter=path_filter,
            strategy=strategy,
            merge=merge,
            time_limit=time_limit,
            result_limit=result_limit,
        )
        return payload
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except OSError:
            pass


async def owner_merge_rows(
    lock: dict[str, Any],
    *,
    query: str,
    search_type: str,
    k: int,
    path_filter: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Loop clamped owner pages until ``k`` rows arrive or the source ends."""
    rows: list[dict[str, Any]] = []
    pagination: dict[str, Any] = {}
    payload: dict[str, Any] = {}
    next_offset = 0
    while len(rows) < k:
        payload = await owner_search(
            lock,
            query=query,
            search_type=search_type,
            page_size=_OWNER_PAGE,
            offset=next_offset,
            path_filter=path_filter,
            strategy="single_hop",
            merge=True,
        )
        batch = list(payload.get("results") or [])
        pagination = dict(payload.get("pagination") or {})
        rows.extend(batch)
        if not batch or not pagination.get("has_more"):
            break
        next_offset += len(batch)
    if len(rows) > k:
        pagination = dict(pagination)
        pagination["has_more"] = True
    return rows[:k] if k >= 0 else rows, pagination, payload


async def _register(reader: Any, writer: Any, lock: dict[str, Any]) -> None:
    import asyncio

    from chunkhound.daemon.ipc import read_frame, write_frame

    frame: dict[str, Any] = {"type": "register", "pid": os.getpid()}
    token = lock.get("auth_token")
    if isinstance(token, str):
        frame["auth_token"] = token
    write_frame(writer, frame)
    await writer.drain()
    ack = await asyncio.wait_for(read_frame(reader), timeout=_HANDSHAKE_TIMEOUT)
    if not isinstance(ack, dict) or ack.get("type") != "registered":
        raise OwnerSearchError("registration failed")


async def _initialize_session(reader: Any, writer: Any) -> None:
    """Real MCP sessions require initialize before tools/call."""
    await _rpc(
        reader,
        writer,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "chunkhound-federator", "version": "0.0.0"},
                "capabilities": {},
            },
        },
        _HANDSHAKE_TIMEOUT,
    )
    from chunkhound.daemon.ipc import write_frame

    write_frame(writer, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    await writer.drain()


async def _call_search(
    reader: Any,
    writer: Any,
    *,
    query: str,
    search_type: str,
    page_size: int,
    offset: int,
    path_filter: str | None,
    strategy: str | None,
    merge: bool,
    time_limit: float | None = None,
    result_limit: int | None = None,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "chunkhound_owner_rows": True,
        "type": search_type,
        "query": query,
        "page_size": page_size,
        "offset": offset,
    }
    if path_filter is not None:
        arguments["path"] = path_filter
    if strategy is not None:
        arguments["strategy"] = strategy
    if not merge:
        arguments["time_limit"] = time_limit
        arguments["result_limit"] = result_limit
    if merge:
        arguments["chunkhound_owner_merge"] = True
        arguments["strategy"] = "single_hop"
    frame = await _rpc(
        reader,
        writer,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "search", "arguments": arguments},
        },
        _CALL_TIMEOUT,
    )
    return _parse_tool_frame(frame)


async def _rpc(
    reader: Any, writer: Any, request: dict[str, Any], timeout: float
) -> Any:
    import asyncio

    from chunkhound.daemon.ipc import read_frame, write_frame

    request_id = request.get("id")
    write_frame(writer, request)
    await writer.drain()
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise OwnerSearchError("timed out")
        frame = await asyncio.wait_for(read_frame(reader), timeout=remaining)
        if isinstance(frame, dict) and frame.get("id") == request_id:
            return frame


def _parse_tool_frame(frame: Any) -> dict[str, Any]:
    if not isinstance(frame, dict):
        raise OwnerSearchError("empty owner response")
    if "error" in frame and "result" not in frame:
        error = frame.get("error")
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise OwnerSearchError(str(message))
    result = frame.get("result")
    if not isinstance(result, dict):
        raise OwnerSearchError("empty owner response")
    if result.get("isError") or result.get("is_error"):
        raise OwnerSearchError(_content_text(result) or "owner search failed")
    text = _content_text(result)
    if not text:
        if "results" in result:
            return result
        raise OwnerSearchError("empty owner response")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise OwnerSearchError("owner response was not JSON") from exc
    if isinstance(payload, dict) and "error" in payload and "results" not in payload:
        error = payload.get("error")
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise OwnerSearchError(str(message))
    if not isinstance(payload, dict):
        raise OwnerSearchError("owner response was not a page")
    return payload


def _content_text(result: dict[str, Any]) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "\n".join(parts)
