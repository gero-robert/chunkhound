"""Resolve a workspace catalog into the repos one command searches."""

from __future__ import annotations

from dataclasses import dataclass

from chunkhound.workspace.catalog import CatalogRepo, WorkspaceCatalog


class ScopeError(ValueError):
    """The requested scope cannot be resolved against this catalog."""


@dataclass(frozen=True)
class ResolvedScope:
    """Repos selected for one command, plus the repo that owns the quota."""

    catalog: WorkspaceCatalog
    repos: tuple[CatalogRepo, ...]
    quota_id: str


def resolve_scope(
    catalog: WorkspaceCatalog | None,
    *,
    scope: str | None = None,
    group: str | None = None,
    repos: list[str] | None = None,
    expand: bool = False,
    allow_expand: bool = False,
) -> ResolvedScope | None:
    """Resolve scope arguments.

    ``None`` means the invocation directory has no catalog and the caller
    keeps today's single-database search. A present catalog with no scope
    arguments resolves to focus.
    """
    if catalog is None:
        if scope is not None or group is not None or repos is not None or expand:
            raise ScopeError(
                "scope, group, repos, and expand require .chunkhound-workspace.json"
            )
        return None

    if expand and not allow_expand:
        raise ScopeError("expand is only valid for research")

    selected = scope if scope is not None else "focus"
    if selected == "focus":
        if group is not None or repos is not None:
            raise ScopeError("scope=focus does not accept group or repos")
        focus = catalog.focus
        if focus is None:
            names = ", ".join(repo.id for repo in catalog.repos)
            raise ScopeError(
                "scope=focus has no catalog repo containing the invocation "
                f"directory. Catalog ids: {names}"
            )
        return ResolvedScope(catalog=catalog, repos=(focus,), quota_id=focus.id)

    if selected == "group":
        if repos is not None:
            raise ScopeError("scope=group does not accept repos")
        if group is None or not group.strip():
            raise ScopeError("scope=group requires a group")
        member_ids = catalog.groups.get(group, ())
        members: list[CatalogRepo] = []
        for repo_id in member_ids:
            repo = catalog.repo(repo_id)
            if repo is None:
                raise ScopeError(f"Unknown repo id in group {group}: {repo_id}")
            members.append(repo)
        matches = tuple(members)
        if not matches:
            raise ScopeError(f"Unknown or empty group: {group}")
        return ResolvedScope(
            catalog=catalog,
            repos=matches,
            quota_id=_quota_id(catalog, matches),
        )

    if selected == "repos":
        if group is not None:
            raise ScopeError("scope=repos does not accept group")
        if not repos:
            raise ScopeError("scope=repos requires repos")
        seen: set[str] = set()
        chosen: list[CatalogRepo] = []
        for repo_id in repos:
            if repo_id in seen:
                raise ScopeError(f"Duplicate repo id: {repo_id}")
            seen.add(repo_id)
            repo = catalog.repo(repo_id)
            if repo is None:
                raise ScopeError(f"Unknown repo id: {repo_id}")
            chosen.append(repo)
        selected_repos = tuple(chosen)
        return ResolvedScope(
            catalog=catalog,
            repos=selected_repos,
            quota_id=_quota_id(catalog, selected_repos),
        )

    if selected == "all":
        if group is not None or repos is not None:
            raise ScopeError("scope=all does not accept group or repos")
        return ResolvedScope(
            catalog=catalog,
            repos=catalog.repos,
            quota_id=_quota_id(catalog, catalog.repos),
        )

    raise ScopeError(f"Unknown scope: {selected}")


def _quota_id(catalog: WorkspaceCatalog, repos: tuple[CatalogRepo, ...]) -> str:
    """Focus keeps the quota when it is selected; otherwise the first id does."""
    if catalog.focus_id is not None and any(
        repo.id == catalog.focus_id for repo in repos
    ):
        return catalog.focus_id
    return repos[0].id
