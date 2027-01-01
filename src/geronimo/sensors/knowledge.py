"""Open Knowledge Format (OKF) static sensor for knowledge/ Markdown files."""

from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import unquote

import yaml  # type: ignore[import-untyped]

from geronimo.sensors.base import Violation

_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---(?:\n|\Z)", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_IGNORED_PREFIXES = ("http://", "https://", "mailto:", "#")


def _extract_frontmatter(text: str) -> dict[str, object] | None:
    """Parse leading YAML frontmatter delimited by ``---`` lines."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _clean_link_target(raw_target: str) -> str:
    """Extract the URL/path portion from a Markdown link destination."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        # Strip optional link title like ./foo.md "Title"
        target = target.split()[0] if target else ""
    return target


def _is_ignored_target(target: str) -> bool:
    """Return True for empty, external, mailto, or anchor-only link targets."""
    if not target:
        return True
    lowered = target.lower()
    if lowered.startswith(_IGNORED_PREFIXES):
        return True
    if _SCHEME_RE.match(target):
        return True
    return False


def _check_markdown_links(
    md_path: Path,
    rel_file: str,
    text: str,
) -> tuple[list[Violation], int]:
    """Validate that relative Markdown links resolve to existing files."""
    violations: list[Violation] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_no, line in enumerate(text.splitlines(), start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                continue

        if in_fence:
            continue

        scrubbed = _INLINE_CODE_RE.sub("", line)
        for link_match in _MD_LINK_RE.finditer(scrubbed):
            target = _clean_link_target(link_match.group(1))
            if _is_ignored_target(target):
                continue

            path_part = target.split("#", 1)[0].split("?", 1)[0]
            path_part = unquote(path_part)
            if not path_part:
                continue

            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                violations.append(
                    Violation(
                        code="OKF_BROKEN_LINK",
                        severity="error",
                        file=rel_file,
                        line=line_no,
                        message=(
                            f"Relative Markdown link '{target}' does not resolve to an "
                            "existing file."
                        ),
                        remediation=(
                            f"Update the link target '{target}' to point to an existing "
                            "file relative to this document, or create the missing file."
                        ),
                        example="[Overview](./overview.md)",
                    )
                )

    return violations, 0 if violations else 1


def validate_knowledge(workload_dir: Path) -> tuple[list[Violation], int]:
    """Validate OKF Markdown files under ``<workload_dir>/knowledge``."""
    root = Path(workload_dir)
    knowledge_dir = root / "knowledge"
    if not knowledge_dir.is_dir():
        return [], 0

    md_files = sorted(
        knowledge_dir.rglob("*.md"),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    violations: list[Violation] = []
    passed = 0

    for md_path in md_files:
        rel_file = md_path.relative_to(root).as_posix()
        text = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")

        frontmatter = _extract_frontmatter(text)
        if frontmatter is None:
            violations.append(
                Violation(
                    code="OKF_MISSING_FRONTMATTER",
                    severity="error",
                    file=rel_file,
                    line=1,
                    message=(
                        f"'{rel_file}' is missing valid '---'-delimited YAML frontmatter."
                    ),
                    remediation=(
                        "Add YAML frontmatter delimited by '---' lines at the top of "
                        "the Markdown file, including a non-empty 'type' field."
                    ),
                    example='---\ntype: workload-overview\ntitle: "Overview"\n---\n',
                )
            )
        else:
            doc_type = frontmatter.get("type")
            if not isinstance(doc_type, str) or not doc_type.strip():
                violations.append(
                    Violation(
                        code="OKF_MISSING_TYPE",
                        severity="error",
                        file=rel_file,
                        line=1,
                        message=(
                            f"Frontmatter in '{rel_file}' is missing a non-empty "
                            "'type' string."
                        ),
                        remediation=(
                            "Add a non-empty string 'type' field to the YAML frontmatter "
                            "(e.g. 'workload-overview')."
                        ),
                        example='---\ntype: workload-overview\ntitle: "Overview"\n---\n',
                    )
                )
            else:
                passed += 1

        link_violations, link_passed = _check_markdown_links(md_path, rel_file, text)
        violations.extend(link_violations)
        passed += link_passed

    return violations, passed
