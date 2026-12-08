"""Load ``chunkhound-workspace.json`` without creating directories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CATALOG_FILENAME = "chunkhound-workspace.json"
_EXPLICIT_DB_SUFFIXES = {".db", ".duckdb"}
_DEFAULT_DB_DIR = Path(".chunkhound") / "db"


class CatalogError(ValueError):
    """The catalog file is present but unusable.

    Absence of the file is the only single-database signal. A malformed
    catalog must not fall back to that path.
    """


@dataclass(frozen=True)
class CatalogRepo:
    """One declared repository and the database file that belongs to it."""

    id: str
    root: Path
    group: str | None
    db_path: Path
    provider: Literal["duckdb", "lancedb"]


@dataclass(frozen=True)
class WorkspaceCatalog:
    """A catalog loaded from the invocation directory."""

    path: Path
    directory: Path
    repos: tuple[CatalogRepo, ...]
    focus_id: str | None

    def repo(self, repo_id: str) -> CatalogRepo | None:
        for item in self.repos:
            if item.id == repo_id:
                return item
        return None

    @property
    def focus(self) -> CatalogRepo | None:
        if self.focus_id is None:
            return None
        return self.repo(self.focus_id)


def catalog_path(invocation_dir: Path) -> Path:
    """Return the catalog path in the invocation directory. Do not search parents."""
    return Path(invocation_dir) / CATALOG_FILENAME


def load_catalog(invocation_dir: Path) -> WorkspaceCatalog | None:
    """Load the catalog in ``invocation_dir`` only.

    Returns None when the file is absent. Any other failure raises
    ``CatalogError`` and must not be treated as a missing catalog.
    """
    directory = Path(invocation_dir)
    path = catalog_path(directory)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Malformed workspace catalog {path}: {exc}") from exc
    return parse_catalog(payload, path, directory)


def parse_catalog(
    payload: Any, catalog_file: Path, invocation_dir: Path
) -> WorkspaceCatalog:
    """Validate a decoded catalog document."""
    if not isinstance(payload, dict):
        raise CatalogError("Workspace catalog must be a JSON object")
    version = payload.get("version")
    if version != 1:
        raise CatalogError(
            f"Unknown workspace catalog version: {version!r}. Expected 1."
        )
    raw_repos = payload.get("repos")
    if not isinstance(raw_repos, list) or not raw_repos:
        raise CatalogError("Workspace catalog repos must be a non-empty list")

    catalog_dir = catalog_file.parent.resolve()
    seen: set[str] = set()
    repos: list[CatalogRepo] = []
    for index, raw in enumerate(raw_repos):
        repos.append(_parse_repo(raw, index, catalog_file, catalog_dir, seen))

    focus_id = _focus_id(repos, Path(invocation_dir))
    return WorkspaceCatalog(
        path=catalog_file,
        directory=Path(invocation_dir),
        repos=tuple(repos),
        focus_id=focus_id,
    )


def locate_database(
    base: Path, provider: str | None = None
) -> tuple[Path, Literal["duckdb", "lancedb"]]:
    """Resolve a database file the way ``DatabaseConfig.get_db_path`` does.

    This never creates directories. ``provider`` None detects an existing
    DuckDB or LanceDB file and otherwise uses the DuckDB default.
    """
    if str(base) == ":memory:":
        raise CatalogError(":memory: is not a catalog database")

    if provider == "duckdb" and base.exists() and base.is_file():
        return base, "duckdb"
    if provider in (None, "duckdb") and base.suffix.lower() in _EXPLICIT_DB_SUFFIXES:
        return base, "duckdb"
    if provider == "lancedb" or (
        provider is None and base.suffix.lower() == ".lancedb"
    ):
        return base, "lancedb"

    chunks = base / "chunks.db"
    lance = base / "lancedb.lancedb"
    if provider == "duckdb":
        return chunks, "duckdb"
    if provider == "lancedb":
        return lance, "lancedb"

    if base.exists() and base.is_file():
        return base, "duckdb"
    if chunks.exists() and not lance.exists():
        return chunks, "duckdb"
    if lance.exists() and not chunks.exists():
        return lance, "lancedb"
    if chunks.exists():
        return chunks, "duckdb"
    return chunks, "duckdb"


def invocation_directory(config: Any, services: Any) -> Path:
    """Directory whose catalog, if any, selects the search scope.

    ``config.target_dir`` is the CLI positional path and the MCP project
    directory. A missing target falls back to the open provider's base
    directory, then the process cwd.
    """
    target = getattr(config, "target_dir", None) if config is not None else None
    if target is not None:
        return Path(target)
    if services is not None:
        provider = getattr(services, "provider", None)
        if provider is not None and hasattr(provider, "get_base_directory"):
            base = provider.get_base_directory()
            if base is not None:
                return Path(base)
    return Path.cwd()


def configured_database_file(path: Path | None, provider: str) -> Path | None:
    """Return the database file a config would open, without creating it."""
    if path is None or str(path) == ":memory:":
        return None
    located, _provider = locate_database(Path(path), provider)
    return located


def _parse_repo(
    raw: Any,
    index: int,
    catalog_file: Path,
    catalog_dir: Path,
    seen: set[str],
) -> CatalogRepo:
    if not isinstance(raw, dict):
        raise CatalogError(f"Workspace catalog repo {index} must be an object")
    repo_id = raw.get("id")
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise CatalogError(f"Workspace catalog repo {index} needs a non-empty id")
    if repo_id in seen:
        raise CatalogError(f"Duplicate workspace catalog id: {repo_id}")
    seen.add(repo_id)

    root_raw = raw.get("root")
    if not isinstance(root_raw, str) or not root_raw.strip():
        raise CatalogError(f"Workspace catalog repo {repo_id} is missing root")
    root = _resolve_root(root_raw, catalog_file, catalog_dir, repo_id)

    group_raw = raw.get("group", None)
    group: str | None
    if group_raw is None:
        group = None
    elif isinstance(group_raw, str) and group_raw.strip():
        group = group_raw
    else:
        raise CatalogError(f"Workspace catalog repo {repo_id} has an invalid group")

    db_raw = raw.get("db", None)
    if db_raw is None:
        db_path, db_provider = locate_database(root / _DEFAULT_DB_DIR, None)
    else:
        db_path, db_provider = _explicit_db(db_raw, root, repo_id)
    if not _is_inside(db_path, root):
        raise CatalogError(
            f"Workspace catalog repo {repo_id} database is outside its root: {db_path}"
        )
    if db_provider not in ("duckdb", "lancedb"):
        raise CatalogError(
            f"Workspace catalog repo {repo_id} has an unknown database provider"
        )
    return CatalogRepo(
        id=repo_id,
        root=root,
        group=group,
        db_path=db_path,
        provider=db_provider,
    )


def _resolve_root(
    root_raw: str, catalog_file: Path, catalog_dir: Path, repo_id: str
) -> Path:
    raw = Path(root_raw)
    if raw.is_absolute():
        return raw.resolve()
    resolved = (catalog_file.parent / raw).resolve()
    if not _is_inside(resolved, catalog_dir):
        raise CatalogError(
            f"Workspace catalog repo {repo_id} root escapes the catalog "
            f"directory: {root_raw}"
        )
    return resolved


def _explicit_db(
    db_raw: Any, root: Path, repo_id: str
) -> tuple[Path, Literal["duckdb", "lancedb"]]:
    if not isinstance(db_raw, str) or not db_raw.strip():
        raise CatalogError(f"Workspace catalog repo {repo_id} has an invalid db")
    if db_raw == ":memory:":
        raise CatalogError(":memory: is not a catalog database")
    raw = Path(db_raw)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if candidate.suffix.lower() == ".lancedb":
        return candidate, "lancedb"
    if (
        candidate.name == "chunks.db"
        or candidate.suffix.lower() in _EXPLICIT_DB_SUFFIXES
    ):
        return candidate, "duckdb"
    if candidate.exists() and candidate.is_file():
        return candidate, "duckdb"
    return locate_database(candidate, None)


def _focus_id(repos: list[CatalogRepo], invocation_dir: Path) -> str | None:
    try:
        invocation = invocation_dir.resolve()
    except OSError:
        invocation = invocation_dir
    matches = [repo for repo in repos if _is_inside(invocation, repo.root)]
    if not matches:
        return None
    return max(matches, key=lambda repo: len(repo.root.parts)).id


def _is_inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False
