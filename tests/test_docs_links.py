"""Automated local Markdown file-link and GitHub-style anchor validator.

Purpose:
    Guards against stale relative file links and broken ``#fragment`` anchors
    across ``README.md``, ``CHANGELOG.md``, and ``docs/*.md``.
Inputs / Outputs:
    Reads tracked Markdown files from the repository root; zero network calls.
Architecture Fit:
    Offline documentation integrity check run as part of the standard test suite.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_HTML_ANCHOR_RE = re.compile(r'(?:id|name)="([^"]+)"')
_FENCED_CODE_RE = re.compile(r"```.*?```", re.S)


def _slugify_github(text: str) -> str:
    """Approximate GitHub Markdown heading slugification."""
    cleaned = re.sub(r"`([^`]+)`", r"\1", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    return cleaned.replace(" ", "-")


def _collect_anchors(md_path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if md_path not in cache:
        content = md_path.read_text(encoding="utf-8")
        seen: dict[str, int] = {}
        anchors: set[str] = set()
        for match in _HEADING_RE.finditer(content):
            base = _slugify_github(match.group(2))
            count = seen.get(base, -1) + 1
            seen[base] = count
            anchors.add(base if count == 0 else f"{base}-{count}")
        for match in _HTML_ANCHOR_RE.finditer(content):
            anchors.add(match.group(1))
        cache[md_path] = anchors
    return cache[md_path]


def test_all_local_markdown_links_and_anchors_resolve() -> None:
    """Every local Markdown file link and ``#fragment`` anchor must exist."""
    docs_md = sorted((_REPO_ROOT / "docs").glob("*.md"))
    if not docs_md:
        # Source distributions intentionally omit docs/*.md (see MANIFEST.in);
        # this validator runs in full repository checkouts and CI.
        pytest.skip("docs/*.md not present in extracted source distribution")
    md_files = [_REPO_ROOT / "README.md", _REPO_ROOT / "CHANGELOG.md"] + docs_md
    anchor_cache: dict[Path, set[str]] = {}
    missing_files: list[tuple[str, str]] = []
    bad_anchors: list[tuple[str, str]] = []
    checked = 0

    for md in md_files:
        text = _FENCED_CODE_RE.sub("", md.read_text(encoding="utf-8"))
        for match in _LINK_RE.finditer(text):
            raw = match.group(1).strip().split()[0]
            if raw.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            checked += 1
            path_part, _, frag = raw.partition("#")
            target = (md.parent / path_part).resolve() if path_part else md
            if not target.exists():
                missing_files.append((md.name, raw))
                continue
            if frag and target.suffix.lower() == ".md":
                anchors = _collect_anchors(target, anchor_cache)
                if frag not in anchors and not any(a.startswith(frag + "-") for a in anchors):
                    bad_anchors.append((md.name, raw))

    assert checked > 0
    assert missing_files == [], f"Missing link targets: {missing_files}"
    assert bad_anchors == [], f"Broken fragment anchors: {bad_anchors}"
