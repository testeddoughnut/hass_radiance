#!/usr/bin/env python3
"""Compute next SemVer release, stamp project metadata, and build release notes.

Designed for the detached sprout-tag release workflow: `main` permanently stays
at version `0.0.0`, while `.github/workflows/release.yml` stamps the computed
release version in a detached commit, validates it, tags `vX.Y.Z`, and publishes
a GitHub Release without pushing to `main`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "custom_components" / "radiance" / "manifest.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

BumpKind = Literal["patch", "minor", "major"]

_SEMVER_TAG_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre_label>alpha|beta|rc)\.(?P<pre_num>0|[1-9]\d*))?$"
)
_PRE_RANK: dict[str, int] = {"alpha": 1, "beta": 2, "rc": 3}

_CONVENTIONAL_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s*(?P<desc>.+)$"
)
_PYPROJECT_VERSION_RE = re.compile(r'^(version\s*=\s*)"[^"]+"', re.MULTILINE)


@dataclass(slots=True, frozen=True)
class SemVerTag:
    """Parsed semantic version tag."""

    raw_tag: str
    major: int
    minor: int
    patch: int
    pre_label: str | None = None
    pre_num: int = 0

    @property
    def base(self) -> tuple[int, int, int]:
        """Return the (major, minor, patch) tuple."""
        return (self.major, self.minor, self.patch)

    @property
    def is_stable(self) -> bool:
        """Return True when the version has no pre-release suffix."""
        return self.pre_label is None

    @property
    def sort_key(self) -> tuple[int, int, int, int, int, int]:
        """Return strict SemVer precedence key (stable > rc > beta > alpha)."""
        if self.pre_label is None:
            return (self.major, self.minor, self.patch, 1, 0, 0)
        return (
            self.major,
            self.minor,
            self.patch,
            0,
            _PRE_RANK[self.pre_label],
            self.pre_num,
        )

    @property
    def version(self) -> str:
        """Return bare version string without leading 'v'."""
        base_str = f"{self.major}.{self.minor}.{self.patch}"
        if self.pre_label is None:
            return base_str
        return f"{base_str}-{self.pre_label}.{self.pre_num}"


@dataclass(slots=True, frozen=True)
class ReleasePlan:
    """Computed target release version and comparison baseline."""

    version: str
    tag: str
    prerelease: bool
    previous_tag: str | None


@dataclass(slots=True, frozen=True)
class CommitEntry:
    """Single git commit parsed from git log."""

    sha: str
    short_sha: str
    subject: str
    body: str = ""


def parse_semver_tag(raw_tag: str) -> SemVerTag | None:
    """Parse a git tag into SemVerTag, or return None if not matching SemVer."""
    tag = raw_tag.strip()
    match = _SEMVER_TAG_RE.match(tag)
    if match is None:
        return None
    pre_label = match.group("pre_label")
    pre_num_str = match.group("pre_num")
    return SemVerTag(
        raw_tag=tag,
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        pre_label=pre_label,
        pre_num=int(pre_num_str) if pre_num_str is not None else 0,
    )


def bump_base(base: tuple[int, int, int], bump: BumpKind) -> tuple[int, int, int]:
    """Increment a (major, minor, patch) base version."""
    major, minor, patch = base
    if bump == "major":
        return (major + 1, 0, 0)
    if bump == "minor":
        return (major, minor + 1, 0)
    if bump == "patch":
        return (major, minor, patch + 1)
    raise ValueError(f"Unsupported bump kind: {bump!r}")


def compute_next_release(
    raw_tags: list[str],
    bump: BumpKind,
    *,
    prerelease: bool = False,
) -> ReleasePlan:
    """Compute the next release version and changelog comparison tag.

    Rules:
    - Let `S` be the highest stable tag (or `0.0.0` if none exists) and `L` be
      the highest tag overall.
    - `target_base = max(bump_base(S.base, bump), L.base if L else (0, 0, 0))`.
    - When `prerelease` is False: release `target_base` as stable (`X.Y.Z`) and
      compare release notes against `S` (the previous stable tag).
    - When `prerelease` is True:
      - If `L` is already a pre-release on `target_base` (`-beta.N`), increment
        to `-beta.(N+1)` (or `-beta.1` if `L` was `-alpha`), otherwise start at
        `target_base-beta.1`. Compare release notes against `L`.
    """
    parsed = [t for raw in raw_tags if (t := parse_semver_tag(raw)) is not None]
    parsed.sort(key=lambda t: t.sort_key)

    stable_tags = [t for t in parsed if t.is_stable]
    latest_stable = stable_tags[-1] if stable_tags else None
    latest_overall = parsed[-1] if parsed else None

    stable_base = latest_stable.base if latest_stable is not None else (0, 0, 0)
    candidate_base = bump_base(stable_base, bump)
    if latest_overall is not None and latest_overall.base > candidate_base:
        target_base = latest_overall.base
    else:
        target_base = candidate_base

    base_str = f"{target_base[0]}.{target_base[1]}.{target_base[2]}"
    existing_versions = {t.version for t in parsed}
    existing_raw_tags = {t.raw_tag for t in parsed}

    if not prerelease:
        version = base_str
        previous_tag = latest_stable.raw_tag if latest_stable is not None else None
    else:
        if (
            latest_overall is not None
            and not latest_overall.is_stable
            and latest_overall.base == target_base
        ):
            if latest_overall.pre_label == "rc":
                raise ValueError(
                    f"Cannot create a beta pre-release after {latest_overall.raw_tag}"
                )
            next_num = (
                latest_overall.pre_num + 1 if latest_overall.pre_label == "beta" else 1
            )
            version = f"{base_str}-beta.{next_num}"
        else:
            version = f"{base_str}-beta.1"
        previous_tag = latest_overall.raw_tag if latest_overall is not None else None

    tag = f"v{version}"
    if version in existing_versions or tag in existing_raw_tags:
        raise ValueError(f"Release tag {tag} already exists")

    return ReleasePlan(
        version=version,
        tag=tag,
        prerelease=prerelease,
        previous_tag=previous_tag,
    )


def list_git_tags(repo_root: Path = REPO_ROOT) -> list[str]:
    """List all git tags in the repository."""
    proc = subprocess.run(
        ["git", "tag", "-l"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def list_commits_since(
    previous_tag: str | None,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[CommitEntry]:
    """List commits from `previous_tag..HEAD` (or full history if None)."""
    rev_range = f"{previous_tag}..HEAD" if previous_tag else "HEAD"
    proc = subprocess.run(
        ["git", "log", rev_range, "--format=%H%x1f%h%x1f%s%x1f%b%x1e"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    commits: list[CommitEntry] = []
    for raw_record in proc.stdout.split("\x1e"):
        record = raw_record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 3)
        if len(parts) < 3:
            continue
        sha, short_sha, subject = parts[0], parts[1], parts[2].strip()
        body = parts[3].strip() if len(parts) == 4 else ""
        commits.append(
            CommitEntry(sha=sha, short_sha=short_sha, subject=subject, body=body)
        )
    return commits


def _is_version_bump_subject(subject: str) -> bool:
    lowered = subject.lower()
    return lowered.startswith(("chore(release):", "chore: bump version"))


def format_release_notes(
    commits: list[CommitEntry],
    *,
    tag: str,
    previous_tag: str | None = None,
    repo: str | None = None,
) -> str:
    """Render categorized Markdown release notes from Conventional Commits."""
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    refactors: list[str] = []
    docs: list[str] = []
    other: list[str] = []
    maintenance: list[str] = []

    for commit in commits:
        if _is_version_bump_subject(commit.subject):
            continue

        match = _CONVENTIONAL_RE.match(commit.subject)
        if match is None:
            other.append(f"- {commit.subject} (`{commit.short_sha}`)")
            continue

        ctype = match.group("type")
        scope = match.group("scope")
        is_breaking = (
            match.group("breaking") == "!"
            or "BREAKING CHANGE:" in commit.body
            or "BREAKING-CHANGE:" in commit.body
        )
        desc = match.group("desc").strip()
        prefix = f"**{scope}**: " if scope else ""
        bullet = f"- {prefix}{desc} (`{commit.short_sha}`)"

        if is_breaking:
            breaking.append(bullet)
        elif ctype == "feat":
            features.append(bullet)
        elif ctype == "fix":
            fixes.append(bullet)
        elif ctype in {"refactor", "perf"}:
            refactors.append(bullet)
        elif ctype == "docs":
            docs.append(bullet)
        elif ctype in {"chore", "ci", "test", "style", "build"}:
            maintenance.append(bullet)
        else:
            other.append(bullet)

    sections: list[tuple[str, list[str]]] = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Refactoring & Performance", refactors),
        ("Documentation", docs),
        ("Other Changes", other),
    ]

    lines: list[str] = []
    for heading, items in sections:
        if items:
            lines.append(f"### {heading}")
            lines.append("")
            lines.extend(items)
            lines.append("")

    if not lines and maintenance:
        lines.append("### Maintenance")
        lines.append("")
        lines.extend(maintenance)
        lines.append("")

    if not lines:
        lines.append("- Maintenance release.")
        lines.append("")

    if repo and previous_tag:
        lines.append(
            f"**Full Changelog**: https://github.com/{repo}/compare/{previous_tag}...{tag}"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def stamp_version(
    version: str,
    *,
    manifest_path: Path = MANIFEST_PATH,
    pyproject_path: Path = PYPROJECT_PATH,
    lock: bool = False,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Write `version` into manifest.json, pyproject.toml, and optionally uv.lock."""
    if parse_semver_tag(version) is None:
        raise ValueError(f"Invalid SemVer version string: {version!r}")

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["version"] = version
    manifest_path.write_text(
        json.dumps(manifest_data, indent=2) + "\n",
        encoding="utf-8",
    )

    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    updated_pyproject, count = _PYPROJECT_VERSION_RE.subn(
        rf'\1"{version}"',
        pyproject_text,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"Failed to locate project.version in {pyproject_path}")
    parsed_toml = tomllib.loads(updated_pyproject)
    if parsed_toml.get("project", {}).get("version") != version:
        raise RuntimeError(f"pyproject.toml version verification failed for {version}")
    pyproject_path.write_text(updated_pyproject, encoding="utf-8")

    if lock:
        subprocess.run(
            ["uv", "lock", "--offline"],
            cwd=repo_root,
            check=True,
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for CI release preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bump",
        choices=("patch", "minor", "major"),
        required=True,
        help="SemVer component to increment.",
    )
    parser.add_argument(
        "--prerelease",
        action="store_true",
        help="Produce a -beta.N pre-release instead of a stable release.",
    )
    parser.add_argument(
        "--stamp",
        action="store_true",
        help="Update manifest.json and pyproject.toml with the computed version.",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        help="Run `uv lock --offline` after stamping.",
    )
    parser.add_argument(
        "--repo",
        help="GitHub owner/repo slug for Full Changelog compare links.",
    )
    parser.add_argument(
        "--notes-file",
        type=Path,
        help="Write generated Markdown release notes to this file.",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        help="Append version/tag/prerelease/previous_tag to GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--step-summary",
        type=Path,
        help="Append a Markdown summary of the release plan to GITHUB_STEP_SUMMARY.",
    )
    args = parser.parse_args(argv)

    tags = list_git_tags(REPO_ROOT)
    plan = compute_next_release(tags, args.bump, prerelease=args.prerelease)

    notes: str | None = None
    if args.notes_file is not None or args.step_summary is not None:
        commits = list_commits_since(plan.previous_tag, repo_root=REPO_ROOT)
        notes = format_release_notes(
            commits,
            tag=plan.tag,
            previous_tag=plan.previous_tag,
            repo=args.repo,
        )

    if args.notes_file is not None and notes is not None:
        args.notes_file.parent.mkdir(parents=True, exist_ok=True)
        args.notes_file.write_text(notes, encoding="utf-8")

    if args.stamp:
        stamp_version(plan.version, lock=args.lock, repo_root=REPO_ROOT)

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"version={plan.version}\n")
            fh.write(f"tag={plan.tag}\n")
            fh.write(f"prerelease={'true' if plan.prerelease else 'false'}\n")
            fh.write(f"previous_tag={plan.previous_tag or ''}\n")

    if args.step_summary is not None and notes is not None:
        channel = "Pre-release (beta)" if plan.prerelease else "Stable"
        prev = f"`{plan.previous_tag}`" if plan.previous_tag else "*(initial)*"
        summary = (
            f"## Release `{plan.tag}`\n\n"
            f"- **Version:** `{plan.version}`\n"
            f"- **Channel:** {channel}\n"
            f"- **Compared against:** {prev}\n\n"
            f"---\n\n{notes}"
        )
        with args.step_summary.open("a", encoding="utf-8") as fh:
            fh.write(summary)

    print(
        f"Prepared release {plan.tag} "
        f"(prerelease={plan.prerelease}, previous_tag={plan.previous_tag})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
