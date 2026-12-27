"""Unit tests for the detached sprout-tag release preparation script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tomllib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
SCRIPT_PATH = SCRIPTS_DIR / "prepare_release.py"


def _load_prepare_release() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_release", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prep = _load_prepare_release()


def test_repo_manifest_and_pyproject_versions_stay_in_sync() -> None:
    """manifest.json and pyproject.toml must always carry identical valid SemVer."""
    manifest_ver = json.loads(
        (REPO_ROOT / "custom_components" / "radiance" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )["version"]
    pyproject_ver = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]

    assert manifest_ver == pyproject_ver
    assert prep.parse_semver_tag(manifest_ver) is not None


@pytest.mark.parametrize(
    ("tags", "bump", "prerelease", "expected_tag", "expected_prev"),
    [
        # Bootstrap with no tags
        ([], "patch", False, "v0.0.1", None),
        ([], "minor", False, "v0.1.0", None),
        ([], "major", False, "v1.0.0", None),
        ([], "minor", True, "v0.1.0-beta.1", None),
        # Normal stable transitions from existing tags
        (["v0.1.0", "v0.1.1", "v0.1.2"], "patch", False, "v0.1.3", "v0.1.2"),
        (["v0.1.0", "v0.1.1", "v0.1.2"], "minor", False, "v0.2.0", "v0.1.2"),
        (["v0.1.0", "v0.1.1", "v0.1.2"], "major", False, "v1.0.0", "v0.1.2"),
        # Starting a pre-release cycle from stable
        (["v0.1.2"], "patch", True, "v0.1.3-beta.1", "v0.1.2"),
        (["v0.1.2"], "minor", True, "v0.2.0-beta.1", "v0.1.2"),
        # Iterating betas within an active pre-release cycle (patch or minor stays on 0.2.0)
        (
            ["v0.1.2", "v0.2.0-beta.1"],
            "patch",
            True,
            "v0.2.0-beta.2",
            "v0.2.0-beta.1",
        ),
        (
            ["v0.1.2", "v0.2.0-beta.1"],
            "minor",
            True,
            "v0.2.0-beta.2",
            "v0.2.0-beta.1",
        ),
        # Multi-digit beta sorting (beta.10 > beta.2)
        (
            ["v0.1.2", "v0.2.0-beta.2", "v0.2.0-beta.10"],
            "patch",
            True,
            "v0.2.0-beta.11",
            "v0.2.0-beta.10",
        ),
        # Graduating active beta to stable compares changelog against last stable
        (
            ["v0.1.2", "v0.2.0-beta.1", "v0.2.0-beta.2"],
            "patch",
            False,
            "v0.2.0",
            "v0.1.2",
        ),
        (
            ["v0.1.2", "v0.2.0-beta.2"],
            "minor",
            False,
            "v0.2.0",
            "v0.1.2",
        ),
        # Escalating mid-beta (patch beta -> minor beta, or minor beta -> major)
        (
            ["v0.1.2", "v0.1.3-beta.1"],
            "minor",
            True,
            "v0.2.0-beta.1",
            "v0.1.3-beta.1",
        ),
        (
            ["v0.1.2", "v0.2.0-beta.2"],
            "major",
            True,
            "v1.0.0-beta.1",
            "v0.2.0-beta.2",
        ),
        (
            ["v0.1.2", "v0.2.0-beta.2"],
            "major",
            False,
            "v1.0.0",
            "v0.1.2",
        ),
        # After graduating v0.2.0, previous pre-releases of 0.2.0 are behind stable
        (
            ["v0.1.2", "v0.2.0-beta.1", "v0.2.0"],
            "patch",
            False,
            "v0.2.1",
            "v0.2.0",
        ),
        # Non-SemVer tags are ignored safely
        (["notes-tag", "v0.1.2"], "patch", False, "v0.1.3", "v0.1.2"),
    ],
)
def test_compute_next_release(
    tags: list[str],
    bump: str,
    prerelease: bool,
    expected_tag: str,
    expected_prev: str | None,
) -> None:
    """Verify monotonic SemVer calculation across stable and beta lifecycles."""
    plan = prep.compute_next_release(tags, bump, prerelease=prerelease)
    assert plan.tag == expected_tag
    assert plan.version == expected_tag.removeprefix("v")
    assert plan.prerelease is prerelease
    assert plan.previous_tag == expected_prev


def test_format_release_notes_categorizes_conventional_commits() -> None:
    """Conventional commits should group cleanly and skip version-bump noise."""
    commits = [
        prep.CommitEntry(
            sha="1" * 40,
            short_sha="1111111",
            subject="feat(stt): add multimodal LLM transcription mode",
        ),
        prep.CommitEntry(
            sha="2" * 40,
            short_sha="2222222",
            subject="fix(conversation): refresh ChatLog prompt on edit",
        ),
        prep.CommitEntry(
            sha="3" * 40,
            short_sha="3333333",
            subject="refactor(stt): remove client-side context-echo filter",
        ),
        prep.CommitEntry(
            sha="4" * 40,
            short_sha="4444444",
            subject="feat(api)!: drop legacy endpoint",
        ),
        prep.CommitEntry(
            sha="5" * 40,
            short_sha="5555555",
            subject="chore: bump version to 0.1.2",
        ),
        prep.CommitEntry(
            sha="6" * 40,
            short_sha="6666666",
            subject="chore(deps): update ruff",
        ),
    ]

    notes = prep.format_release_notes(
        commits,
        tag="v0.2.0",
        previous_tag="v0.1.2",
        repo="testeddoughnut/hass_radiance",
    )

    assert (
        "### Breaking Changes\n\n- **api**: drop legacy endpoint (`4444444`)" in notes
    )
    assert (
        "### Features\n\n- **stt**: add multimodal LLM transcription mode (`1111111`)"
        in notes
    )
    assert (
        "### Bug Fixes\n\n- **conversation**: refresh ChatLog prompt on edit (`2222222`)"
        in notes
    )
    assert (
        "### Refactoring & Performance\n\n"
        "- **stt**: remove client-side context-echo filter (`3333333`)" in notes
    )
    assert "bump version" not in notes
    assert "update ruff" not in notes
    assert (
        "**Full Changelog**: "
        "https://github.com/testeddoughnut/hass_radiance/compare/v0.1.2...v0.2.0"
        in notes
    )


def test_format_release_notes_maintenance_fallback() -> None:
    """Releases with only chore/ci commits should fall back to Maintenance section."""
    commits = [
        prep.CommitEntry(
            sha="a" * 40,
            short_sha="aaaaaaa",
            subject="chore(ci): tighten workflow permissions",
        ),
    ]
    notes = prep.format_release_notes(commits, tag="v0.1.3", previous_tag="v0.1.2")
    assert (
        "### Maintenance\n\n- **ci**: tighten workflow permissions (`aaaaaaa`)" in notes
    )


def test_stamp_version_updates_manifest_and_pyproject(tmp_path: Path) -> None:
    """stamp_version should update both files cleanly without mangling TOML."""
    manifest = tmp_path / "manifest.json"
    pyproject = tmp_path / "pyproject.toml"
    manifest.write_text(
        json.dumps({"domain": "radiance", "version": "0.0.0"}, indent=2) + "\n",
        encoding="utf-8",
    )
    pyproject.write_text(
        '[project]\nname = "hass-radiance"\nversion = "0.0.0"\n'
        'description = "Keep me"\n',
        encoding="utf-8",
    )

    prep.stamp_version(
        "0.2.0-beta.1",
        manifest_path=manifest,
        pyproject_path=pyproject,
        lock=False,
    )

    assert json.loads(manifest.read_text(encoding="utf-8"))["version"] == "0.2.0-beta.1"
    parsed_toml = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert parsed_toml["project"]["version"] == "0.2.0-beta.1"
    assert parsed_toml["project"]["description"] == "Keep me"
