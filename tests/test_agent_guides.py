"""Consistency checks for AGENTS.md, CLAUDE.md, and Agent Skills."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest
import yaml  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = REPO_ROOT / "AGENTS.md"
CLAUDE_MD = REPO_ROOT / "CLAUDE.md"
SKILLS_DIR = REPO_ROOT / "skills"
MCP_SERVER_PY = REPO_ROOT / "src" / "geronimo" / "mcp_server" / "server.py"

EXPECTED_SKILLS = (
    "deploy-http-model",
    "deploy-batch-job",
    "deploy-mcp-server",
    "deploy-model-spa",
    "debug-deployment",
)

LEGACY_TERMS = (
    "DataSource",
    "FeatureSet",
    "BatchPipeline",
    "ArtifactStore",
    "MonitoringConfig",
    "Metaflow",
    "Pulumi",
    "Evidently",
    "wny_real_estate_comp_model",
    "geographic_feature_store",
    "comp_model",
)

_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---(?:\n|\Z)", re.DOTALL)
_SKILL_PATH_RE = re.compile(r"skills/[a-z0-9-]+/SKILL\.md")
_CLOUD_TOOL_RE = re.compile(r"\bcloud\.([a-z][a-z0-9_]*)\b")


def _extract_frontmatter(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = _FRONTMATTER_RE.match(text)
    assert match is not None, f"{path} is missing leading '---'-delimited YAML frontmatter"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict), f"{path} frontmatter must parse as a YAML mapping"
    return parsed


def _registered_mcp_tools() -> set[str]:
    source = MCP_SERVER_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MCP_SERVER_PY))
    tools: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            func = decorator.func
            if not (isinstance(func, ast.Attribute) and func.attr == "tool"):
                continue
            for kw in decorator.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    tools.add(kw.value.value)
    assert tools, f"No @server.tool registrations found in {MCP_SERVER_PY}"
    return tools


def _all_guide_files() -> list[Path]:
    return [
        AGENTS_MD,
        CLAUDE_MD,
        *(SKILLS_DIR / name / "SKILL.md" for name in EXPECTED_SKILLS),
    ]


def test_root_guide_line_counts() -> None:
    agents_lines = AGENTS_MD.read_text(encoding="utf-8").splitlines()
    claude_lines = CLAUDE_MD.read_text(encoding="utf-8").splitlines()
    assert len(agents_lines) <= 100, f"AGENTS.md has {len(agents_lines)} lines (max 100)"
    assert len(claude_lines) <= 30, f"CLAUDE.md has {len(claude_lines)} lines (max 30)"


@pytest.mark.parametrize("guide_path", [AGENTS_MD, CLAUDE_MD])
def test_root_guides_have_no_legacy_references(guide_path: Path) -> None:
    text = guide_path.read_text(encoding="utf-8")
    for term in LEGACY_TERMS:
        assert term not in text, f"{guide_path.name} still references legacy term {term!r}"


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_files_exist_with_valid_frontmatter(skill_name: str) -> None:
    skill_path = SKILLS_DIR / skill_name / "SKILL.md"
    assert skill_path.is_file(), f"Missing skill file: {skill_path}"
    fm = _extract_frontmatter(skill_path)
    name = fm.get("name")
    description = fm.get("description")
    assert isinstance(name, str) and name == skill_name, (
        f"{skill_path} frontmatter 'name' must equal {skill_name!r}, got {name!r}"
    )
    assert isinstance(description, str) and description.strip(), (
        f"{skill_path} frontmatter 'description' must be a non-empty string"
    )


def test_referenced_skill_paths_exist_and_are_complete() -> None:
    expected_paths = {f"skills/{name}/SKILL.md" for name in EXPECTED_SKILLS}

    agents_refs = set(_SKILL_PATH_RE.findall(AGENTS_MD.read_text(encoding="utf-8")))
    claude_refs = set(_SKILL_PATH_RE.findall(CLAUDE_MD.read_text(encoding="utf-8")))

    assert agents_refs == expected_paths, (
        f"AGENTS.md skill references mismatch: {agents_refs ^ expected_paths}"
    )
    assert claude_refs == expected_paths, (
        f"CLAUDE.md skill references mismatch: {claude_refs ^ expected_paths}"
    )

    for guide_path in _all_guide_files():
        for rel_path in _SKILL_PATH_RE.findall(guide_path.read_text(encoding="utf-8")):
            assert (REPO_ROOT / rel_path).is_file(), (
                f"{guide_path} references missing skill path: {rel_path}"
            )


def test_all_mentioned_cloud_tools_exist_in_mcp_server() -> None:
    registered = _registered_mcp_tools()
    mentioned: set[str] = set()

    for guide_path in _all_guide_files():
        text = guide_path.read_text(encoding="utf-8")
        for match in _CLOUD_TOOL_RE.finditer(text):
            tool_name = f"cloud.{match.group(1)}"
            mentioned.add(tool_name)
            assert tool_name in registered, (
                f"{guide_path.relative_to(REPO_ROOT)} mentions unknown MCP tool {tool_name!r}"
            )

    assert mentioned == registered, (
        f"MCP tools missing from guide docs: {registered - mentioned}"
    )
