"""SPA build and output static sensor."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from geronimo.contracts import SpaManifest
from geronimo.sensors.base import SensorInfraError, Violation

_LOCALHOST_URL_RE = re.compile(
    r"(?:https?|wss?)://(?:localhost|127\.0\.0\.1)(?::\d+)?(?:/[^\s\"'`<>)]*)?",
    re.IGNORECASE,
)

_SCANNED_SUFFIXES = frozenset({".js", ".html"})


def validate_spa(
    workload_dir: Path,
    manifest: SpaManifest,
) -> tuple[list[Violation], int]:
    """Build an SPA workload and inspect its static output artifacts.

    Raises:
        SensorInfraError: If the build command executable is not installed on PATH.
    """
    root = Path(workload_dir)
    cmd = shlex.split(manifest.build_command)
    if not cmd:
        return (
            [
                Violation(
                    code="SPA_BUILD_FAILED",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message="SPA build_command is empty.",
                    remediation=(
                        "Set build_command in geronimo.yaml to a valid build command."
                    ),
                    example="build_command: npm run build",
                )
            ],
            0,
        )

    executable = cmd[0]
    if shutil.which(executable) is None:
        raise SensorInfraError(
            f"Required build executable '{executable}' is not installed or not on PATH."
        )

    env = dict(os.environ)
    env.update(manifest.env)
    result = subprocess.run(
        cmd,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if len(detail) > 400:
            detail = detail[:400] + "..."
        msg = f"Build command '{manifest.build_command}' exited with code {result.returncode}."
        if detail:
            msg = f"{msg} Output: {detail}"
        return (
            [
                Violation(
                    code="SPA_BUILD_FAILED",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=msg,
                    remediation=(
                        f"Fix the build error and verify `{manifest.build_command}` "
                        "succeeds locally."
                    ),
                    example="build_command: npm run build",
                )
            ],
            0,
        )

    violations: list[Violation] = []
    passed = 1  # build succeeded

    build_dir_path = root / manifest.build_dir
    index_rel = f"{manifest.build_dir.rstrip('/')}/index.html"
    index_path = build_dir_path / "index.html"
    if not index_path.is_file():
        violations.append(
            Violation(
                code="SPA_MISSING_INDEX_HTML",
                severity="error",
                file=index_rel,
                line=None,
                message=(
                    f"Expected SPA entrypoint '{index_rel}' was not found after build."
                ),
                remediation=(
                    f"Ensure '{manifest.build_command}' writes index.html into "
                    f"'{manifest.build_dir}/', or update build_dir in geronimo.yaml."
                ),
                example=f"build_dir: {manifest.build_dir}",
            )
        )
    else:
        passed += 1

    env_var = manifest.api_url_env_var or "VITE_API_URL"
    localhost_found = False
    if build_dir_path.is_dir():
        built_files = sorted(
            (
                p
                for p in build_dir_path.rglob("*")
                if p.is_file() and p.suffix.lower() in _SCANNED_SUFFIXES
            ),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        for file_path in built_files:
            rel_path = file_path.relative_to(root).as_posix()
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for line_no, line in enumerate(text.splitlines(), start=1):
                for match in _LOCALHOST_URL_RE.finditer(line):
                    localhost_found = True
                    url = match.group(0)
                    violations.append(
                        Violation(
                            code="SPA_HARDCODED_LOCALHOST",
                            severity="error",
                            file=rel_path,
                            line=line_no,
                            message=(
                                f"Built asset contains hardcoded loopback URL '{url}'."
                            ),
                            remediation=(
                                "Replace hardcoded localhost/127.0.0.1 URLs with "
                                f"configuration read from '{env_var}'."
                            ),
                            example=f'const apiUrl = import.meta.env.{env_var} || "";',
                        )
                    )

    if build_dir_path.is_dir() and not localhost_found:
        passed += 1

    return violations, passed
