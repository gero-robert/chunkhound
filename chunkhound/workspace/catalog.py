"""Load ``.chunkhound-workspace.json`` without creating directories."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from chunkhound.core.config._utils import read_json_file

CATALOG_FILENAME = ".chunkhound-workspace.json"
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
    groups: tuple[str, ...]
    db_path: Path
    provider: Literal["duckdb"]


@dataclass(frozen=True)
class WorkspaceCatalog:
    """Repositories and groups selected for one invocation."""

    path: Path
    directory: Path
    repos: tuple[CatalogRepo, ...]
    groups: dict[str, tuple[str, ...]]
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
    """Return the project-folder workspace file. Do not search parents."""
    return Path(invocation_dir) / CATALOG_FILENAME


def central_catalog_candidates(home: Path | None = None) -> list[Path]:
    """Return ``.chunkhound-workspace.json`` in the global-config directories.

    The directory order matches ``Config.get_global_config_candidates``.
    The first existing file wins. This filename is the only one checked.
    """
    root = Path.home() if home is None else Path(home)
    return [
        root / ".config" / "chunkhound" / CATALOG_FILENAME,
        root / ".chunkhound" / CATALOG_FILENAME,
        root / CATALOG_FILENAME,
    ]


def central_catalog_path(home: Path | None = None) -> Path | None:
    """Return the central workspace file, if one exists.

    ``CHUNKHOUND_GLOBAL_CONFIG_FILE`` pins the directory the way it pins the
    global config file: the workspace file beside that path is the only
    candidate. A missing file does not fall through to the home directories.
    """
    env_global = os.getenv("CHUNKHOUND_GLOBAL_CONFIG_FILE")
    if env_global:
        candidate = Path(env_global).parent / CATALOG_FILENAME
        return candidate if candidate.is_file() else None
    for candidate in central_catalog_candidates(home):
        if candidate.is_file():
            return candidate
    return None


def load_catalog(
    invocation_dir: Path, *, home: Path | None = None
) -> WorkspaceCatalog | None:
    """Load the central workspace file and any project groups overlay.

    The central file lists the repositories. It uses the same location rules
    as the global config. A ``.chunkhound-workspace.json`` in
    ``invocation_dir`` adds groups when it is a different file. When no
    central file exists, that project file is the catalog.

    Returns None when neither file exists. A malformed file raises
    ``CatalogError`` and must not be treated as a missing catalog.
    """
    directory = Path(invocation_dir)
    local = catalog_path(directory)
    central = central_catalog_path(home)
    local_file = local if local.is_file() else None
    if (
        local_file is not None
        and central is not None
        and _same_path(local_file, central)
    ):
        local_file = None
    if central is None:
        if local_file is None:
            return None
        payload = _read_payload(local_file)
        if isinstance(payload, dict) and "repos" not in payload and "groups" in payload:
            raise CatalogError(
                f"Project workspace file {local_file} adds groups and needs a "
                f"central {CATALOG_FILENAME}."
            )
        return parse_catalog(payload, local_file, directory)
    catalog = _load_catalog_file(central, directory)
    if local_file is None:
        return catalog
    return _overlay_project_groups(catalog, local_file)


def catalog_lists_repositories(path: Path) -> bool:
    """Return whether ``path`` names repositories.

    A project file that only adds groups does not. A missing file does not.
    An unreadable or malformed file does, so it cannot widen a forwarded read.
    """
    if not path.is_file():
        return False
    try:
        payload = _read_payload(path)
    except CatalogError:
        return True
    if not isinstance(payload, dict):
        return True
    repos = payload.get("repos")
    if isinstance(repos, list) and repos:
        return True
    if "repos" not in payload and isinstance(payload.get("groups"), dict):
        return False
    return True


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
    single_groups: list[str | None] = []
    for index, raw in enumerate(raw_repos):
        repo, single_group = _parse_repo(raw, index, catalog_file, catalog_dir, seen)
        repos.append(repo)
        single_groups.append(single_group)
    if "groups" in payload and not isinstance(payload["groups"], dict):
        raise CatalogError("Workspace catalog groups must be an object")
    groups = _group_membership(payload.get("groups"), repos, single_groups)
    repos = _assign_groups(repos, groups)

    focus_id = _focus_id(repos, Path(invocation_dir))
    return WorkspaceCatalog(
        path=catalog_file,
        directory=Path(invocation_dir),
        repos=tuple(repos),
        groups=groups,
        focus_id=focus_id,
    )


def locate_database(
    base: Path, provider: str | None = None
) -> tuple[Path, Literal["duckdb"]]:
    """Resolve a DuckDB file the way ``DatabaseConfig.get_db_path`` does.

    This never creates directories. An explicit ``.lancedb`` path, or a
    leftover LanceDB directory with no DuckDB file, is a ``CatalogError``.
    """
    if str(base) == ":memory:":
        raise CatalogError(":memory: is not a catalog database")
    if provider not in (None, "duckdb"):
        raise CatalogError(
            f"Unsupported database provider {provider!r}. "
            "ChunkHound supports DuckDB only."
        )

    from chunkhound.core.config.database_config import DatabaseConfig
    from chunkhound.core.exceptions.core import UnsupportedDatabaseError

    try:
        resolved = DatabaseConfig(
            path=base, provider="duckdb", read_only=True
        ).get_db_path(create_dirs=False)
    except UnsupportedDatabaseError as exc:
        raise CatalogError(str(exc)) from exc
    return resolved, "duckdb"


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
) -> tuple[CatalogRepo, str | None]:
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
    if db_provider != "duckdb":
        raise CatalogError(
            f"Workspace catalog repo {repo_id} has an unknown database provider"
        )
    return (
        CatalogRepo(
            id=repo_id,
            root=root,
            groups=(),
            db_path=db_path,
            provider=db_provider,
        ),
        group,
    )


def _group_membership(
    raw_groups: Any,
    repos: list[CatalogRepo],
    single_groups: list[str | None],
) -> dict[str, tuple[str, ...]]:
    """Return each group name and its repo ids.

    Ids in the ``groups`` object stay in the order written there. A repo
    ``group`` field appends that repo when the object did not already list it.
    """
    repo_ids = {repo.id for repo in repos}
    order: dict[str, list[str]] = {}
    if raw_groups is not None:
        if not isinstance(raw_groups, dict):
            raise CatalogError("Workspace catalog groups must be an object")
        for name, members in raw_groups.items():
            if not isinstance(name, str) or not name.strip():
                raise CatalogError(
                    "Workspace catalog group names must be non-empty strings"
                )
            if name in order:
                raise CatalogError(f"Duplicate workspace catalog group: {name}")
            if not isinstance(members, list) or not members:
                raise CatalogError(
                    f"Workspace catalog group {name} must list at least one repo id"
                )
            seen: set[str] = set()
            chosen: list[str] = []
            for member in members:
                if not isinstance(member, str) or not member.strip():
                    raise CatalogError(
                        f"Workspace catalog group {name} has an invalid repo id"
                    )
                if member in seen:
                    raise CatalogError(f"Duplicate repo id in group {name}: {member}")
                if member not in repo_ids:
                    raise CatalogError(f"Unknown repo id in group {name}: {member}")
                seen.add(member)
                chosen.append(member)
            order[name] = chosen

    for repo, single_group in zip(repos, single_groups, strict=True):
        if single_group is None:
            continue
        members = order.setdefault(single_group, [])
        if repo.id not in members:
            members.append(repo.id)
    return {name: tuple(members) for name, members in order.items()}


def _overlay_project_groups(
    catalog: WorkspaceCatalog, local_file: Path
) -> WorkspaceCatalog:
    """Add groups from the project file. The project file cannot list repos."""
    payload = _read_payload(local_file)
    if not isinstance(payload, dict):
        raise CatalogError(f"Project workspace file {local_file} must be a JSON object")
    if "repos" in payload:
        raise CatalogError(
            f"Project workspace file {local_file} cannot list repos. "
            f"Repositories belong in the central {CATALOG_FILENAME}."
        )
    version = payload.get("version", 1)
    if version != 1:
        raise CatalogError(
            f"Unknown workspace catalog version: {version!r}. Expected 1."
        )
    if "groups" not in payload:
        raise CatalogError(
            f"Project workspace file {local_file} must add a groups object"
        )
    if not isinstance(payload["groups"], dict):
        raise CatalogError("Workspace catalog groups must be an object")
    extra = _group_membership(
        payload["groups"],
        list(catalog.repos),
        [None] * len(catalog.repos),
    )
    groups = _union_groups(catalog.groups, extra)
    repos = _assign_groups(list(catalog.repos), groups)
    return replace(catalog, repos=tuple(repos), groups=groups)


def _union_groups(
    base: dict[str, tuple[str, ...]],
    extra: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Keep central ids first, then project ids that are not already listed."""
    merged: dict[str, list[str]] = {name: list(ids) for name, ids in base.items()}
    for name, ids in extra.items():
        slot = merged.setdefault(name, [])
        for repo_id in ids:
            if repo_id not in slot:
                slot.append(repo_id)
    return {name: tuple(ids) for name, ids in merged.items()}


def _load_catalog_file(path: Path, invocation_dir: Path) -> WorkspaceCatalog:
    return parse_catalog(_read_payload(path), path, invocation_dir)


def _read_payload(path: Path) -> Any:
    try:
        return read_json_file(path)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Malformed workspace catalog {path}: {exc}") from exc


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def _assign_groups(
    repos: list[CatalogRepo], groups: dict[str, tuple[str, ...]]
) -> list[CatalogRepo]:
    assigned: list[CatalogRepo] = []
    for repo in repos:
        names = tuple(name for name, members in groups.items() if repo.id in members)
        assigned.append(replace(repo, groups=names))
    return assigned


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
) -> tuple[Path, Literal["duckdb"]]:
    if not isinstance(db_raw, str) or not db_raw.strip():
        raise CatalogError(f"Workspace catalog repo {repo_id} has an invalid db")
    if db_raw == ":memory:":
        raise CatalogError(":memory: is not a catalog database")
    raw = Path(db_raw)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    return locate_database(candidate, "duckdb")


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
