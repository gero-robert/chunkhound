"""Contract: a workspace catalog resolves roots and scope without searching."""

import json
from pathlib import Path

import pytest

from chunkhound.workspace.catalog import (
    CatalogError,
    catalog_path,
    load_catalog,
    parse_catalog,
)
from chunkhound.workspace.scope import ScopeError, resolve_scope


def _write_catalog(directory: Path, repos: list[dict]) -> Path:
    path = catalog_path(directory)
    path.write_text(
        json.dumps({"version": 1, "repos": repos}),
        encoding="utf-8",
    )
    return path


def test_missing_catalog_is_single_database_and_creates_nothing(tmp_path: Path) -> None:
    before = set(tmp_path.iterdir())
    assert load_catalog(tmp_path) is None
    assert resolve_scope(None) is None
    assert set(tmp_path.iterdir()) == before


def test_missing_catalog_rejects_scope_arguments() -> None:
    with pytest.raises(ScopeError, match="chunkhound-workspace.json"):
        resolve_scope(None, scope="all")
    with pytest.raises(ScopeError, match="chunkhound-workspace.json"):
        resolve_scope(None, group="search")
    with pytest.raises(ScopeError, match="chunkhound-workspace.json"):
        resolve_scope(None, repos=["a"])
    with pytest.raises(ScopeError, match="chunkhound-workspace.json"):
        resolve_scope(None, expand=True)


def test_malformed_catalog_is_not_a_missing_catalog(tmp_path: Path) -> None:
    catalog_path(tmp_path).write_text("{", encoding="utf-8")
    with pytest.raises(CatalogError, match="Malformed"):
        load_catalog(tmp_path)


def test_unknown_version_and_duplicate_ids_fail(tmp_path: Path) -> None:
    path = catalog_path(tmp_path)
    path.write_text(json.dumps({"version": 2, "repos": []}), encoding="utf-8")
    with pytest.raises(CatalogError, match="version"):
        load_catalog(tmp_path)

    path.write_text(
        json.dumps(
            {
                "version": 1,
                "repos": [
                    {"id": "a", "root": "."},
                    {"id": "a", "root": "."},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match="Duplicate"):
        load_catalog(tmp_path)


def test_absolute_root_may_sit_outside_and_relative_parent_may_not(
    tmp_path: Path,
) -> None:
    catalog_dir = tmp_path / "workspace"
    catalog_dir.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    _write_catalog(catalog_dir, [{"id": "out", "root": str(outside)}])
    loaded = load_catalog(catalog_dir)
    assert loaded is not None
    assert loaded.repos[0].root == outside.resolve()
    assert not (outside / ".chunkhound").exists()

    _write_catalog(catalog_dir, [{"id": "escape", "root": ".."}])
    with pytest.raises(CatalogError, match="escapes"):
        load_catalog(catalog_dir)


def test_explicit_db_must_stay_inside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "other.duckdb"
    payload = {
        "version": 1,
        "repos": [{"id": "repo", "root": str(root), "db": str(outside)}],
    }
    with pytest.raises(CatalogError, match="outside its root"):
        parse_catalog(payload, catalog_path(tmp_path), tmp_path)

    with pytest.raises(CatalogError, match=":memory:"):
        parse_catalog(
            {
                "version": 1,
                "repos": [{"id": "repo", "root": str(root), "db": ":memory:"}],
            },
            catalog_path(tmp_path),
            tmp_path,
        )
    with pytest.raises(CatalogError, match="lancedb"):
        parse_catalog(
            {
                "version": 1,
                "repos": [{"id": "repo", "root": str(root), "db": "old.lancedb"}],
            },
            catalog_path(tmp_path),
            tmp_path,
        )


def test_omitted_db_detects_layout_without_mkdir(tmp_path: Path) -> None:
    payload = {"version": 1, "repos": [{"id": "repo", "root": ".", "group": "app"}]}
    catalog = parse_catalog(payload, catalog_path(tmp_path), tmp_path)
    repo = catalog.repos[0]
    assert repo.provider == "duckdb"
    assert repo.db_path == (tmp_path / ".chunkhound" / "db" / "chunks.db").resolve()
    assert not repo.db_path.parent.exists()

    lance = tmp_path / ".chunkhound" / "db" / "lancedb.lancedb"
    lance.mkdir(parents=True)
    with pytest.raises(CatalogError, match="lancedb"):
        parse_catalog(payload, catalog_path(tmp_path), tmp_path)

    chunks = tmp_path / ".chunkhound" / "db" / "chunks.db"
    chunks.write_text("", encoding="utf-8")
    both = parse_catalog(payload, catalog_path(tmp_path), tmp_path)
    assert both.repos[0].provider == "duckdb"
    assert both.repos[0].db_path == chunks.resolve()


def test_legacy_db_directory_file_is_duckdb(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    legacy = root / ".chunkhound" / "db"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("", encoding="utf-8")
    catalog = parse_catalog(
        {"version": 1, "repos": [{"id": "repo", "root": str(root)}]},
        catalog_path(tmp_path),
        tmp_path,
    )
    assert catalog.repos[0].provider == "duckdb"
    assert catalog.repos[0].db_path == legacy.resolve()


def test_focus_is_the_longest_containing_root(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    catalog = parse_catalog(
        {
            "version": 1,
            "repos": [
                {"id": "outer", "root": str(outer), "group": "app"},
                {"id": "inner", "root": str(inner), "group": "app"},
                {"id": "sibling", "root": str(sibling), "group": "other"},
            ],
        },
        catalog_path(tmp_path),
        inner,
    )
    assert catalog.focus_id == "inner"
    resolved = resolve_scope(catalog)
    assert resolved is not None
    assert [repo.id for repo in resolved.repos] == ["inner"]
    assert resolved.quota_id == "inner"


def test_focus_names_ids_when_the_invocation_directory_is_outside(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    catalog = parse_catalog(
        {"version": 1, "repos": [{"id": "repo", "root": str(repo)}]},
        catalog_path(elsewhere),
        elsewhere,
    )
    with pytest.raises(ScopeError, match="repo"):
        resolve_scope(catalog, scope="focus")


def test_scope_table(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    catalog = parse_catalog(
        {
            "version": 1,
            "repos": [
                {"id": "a", "root": str(root), "group": "app"},
                {"id": "b", "root": str(root / "missing-b"), "group": "app"},
                {"id": "c", "root": str(root / "missing-c"), "group": "other"},
            ],
        },
        catalog_path(root),
        root,
    )
    grouped = resolve_scope(catalog, scope="group", group="app")
    assert grouped is not None
    assert [repo.id for repo in grouped.repos] == ["a", "b"]
    assert grouped.quota_id == "a"

    listed = resolve_scope(catalog, scope="repos", repos=["c", "b"])
    assert listed is not None
    assert [repo.id for repo in listed.repos] == ["c", "b"]
    assert listed.quota_id == "c"

    everyone = resolve_scope(catalog, scope="all")
    assert everyone is not None
    assert [repo.id for repo in everyone.repos] == ["a", "b", "c"]
    assert everyone.quota_id == "a"

    with pytest.raises(ScopeError, match="Unknown or empty group"):
        resolve_scope(catalog, scope="group", group="missing")
    with pytest.raises(ScopeError, match="Unknown repo id: z"):
        resolve_scope(catalog, scope="repos", repos=["a", "z"])
    with pytest.raises(ScopeError, match="Duplicate repo id: a"):
        resolve_scope(catalog, scope="repos", repos=["a", "a"])
    with pytest.raises(ScopeError, match="expand is only valid for research"):
        resolve_scope(catalog, expand=True)

    expanded = resolve_scope(catalog, expand=True, allow_expand=True)
    assert expanded is not None
    assert [repo.id for repo in expanded.repos] == ["a"]


def test_groups_object_lists_members_and_allows_several_groups(tmp_path: Path) -> None:
    roots = {name: tmp_path / name for name in ("a", "b", "c")}
    catalog = parse_catalog(
        {
            "version": 1,
            "repos": [{"id": name, "root": str(path)} for name, path in roots.items()],
            "groups": {"checkout": ["b", "a"], "daily": ["a"]},
        },
        catalog_path(tmp_path),
        tmp_path,
    )
    checkout = resolve_scope(catalog, scope="group", group="checkout")
    assert checkout is not None
    assert [repo.id for repo in checkout.repos] == ["b", "a"]
    assert checkout.quota_id == "b"
    daily = resolve_scope(catalog, scope="group", group="daily")
    assert daily is not None
    assert [repo.id for repo in daily.repos] == ["a"]
    assert catalog.repo("a") is not None
    assert catalog.repo("a").groups == ("checkout", "daily")
    assert catalog.repo("b").groups == ("checkout",)
    assert catalog.repo("c").groups == ()


def test_repo_group_field_joins_a_groups_list(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    catalog = parse_catalog(
        {
            "version": 1,
            "repos": [
                {"id": "a", "root": str(root), "group": "app"},
                {"id": "b", "root": str(root / "b")},
            ],
            "groups": {"app": ["b"]},
        },
        catalog_path(root),
        root,
    )
    grouped = resolve_scope(catalog, scope="group", group="app")
    assert grouped is not None
    assert [repo.id for repo in grouped.repos] == ["b", "a"]


def test_groups_null_is_malformed(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    base = {
        "version": 1,
        "repos": [{"id": "a", "root": str(root), "group": "app"}],
    }
    with pytest.raises(CatalogError, match="groups must be an object"):
        parse_catalog({**base, "groups": None}, catalog_path(tmp_path), tmp_path)
    with pytest.raises(CatalogError, match="groups must be an object"):
        parse_catalog({**base, "groups": ["a"]}, catalog_path(tmp_path), tmp_path)


def test_groups_object_rejects_unknown_duplicate_and_empty_members(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    base = {"version": 1, "repos": [{"id": "a", "root": str(root)}]}
    with pytest.raises(CatalogError, match="Unknown repo id in group app: z"):
        parse_catalog(
            {**base, "groups": {"app": ["z"]}}, catalog_path(tmp_path), tmp_path
        )
    with pytest.raises(CatalogError, match="Duplicate repo id in group app: a"):
        parse_catalog(
            {**base, "groups": {"app": ["a", "a"]}}, catalog_path(tmp_path), tmp_path
        )
    with pytest.raises(CatalogError, match="must list at least one repo id"):
        parse_catalog({**base, "groups": {"app": []}}, catalog_path(tmp_path), tmp_path)
