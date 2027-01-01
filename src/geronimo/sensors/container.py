"""Container hygiene static sensor for Dockerfile and .dockerignore."""

from __future__ import annotations

from pathlib import Path
import re

from geronimo.contracts import BatchManifest, HttpManifest, McpManifest
from geronimo.sensors.base import Violation

REQUIRED_DOCKERIGNORE_ENTRIES = (".venv", ".git", ".env")

_INSTRUCTION_RE = re.compile(r"^([A-Za-z]+)\s+(.*)$")
_FROM_FLAG_RE = re.compile(r"^--[A-Za-z0-9-]+=\S+\s+")
_AS_STAGE_RE = re.compile(r"\s+[Aa][Ss]\s+([A-Za-z0-9._-]+)$")


def _is_image_pinned(image_ref: str, stages: set[str]) -> bool:
    """Return True if a Docker FROM image reference is pinned or refers to a stage."""
    lowered = image_ref.lower()
    if lowered == "scratch" or lowered in stages:
        return True
    if "@sha256:" in lowered or "@sha512:" in lowered:
        return True
    # Strip any registry port (colon before the last slash) before checking for tag.
    last_slash = image_ref.rfind("/")
    last_colon = image_ref.rfind(":")
    if last_colon <= last_slash:
        return False
    tag = image_ref[last_colon + 1 :].strip()
    if not tag or tag.lower() == "latest":
        return False
    return True


def _is_non_root_uid_1000(user_spec: str) -> bool:
    """Return True if a USER directive runs as UID 1000 (and not group 0/root)."""
    parts = user_spec.strip().split(":", 1)
    uid = parts[0].strip()
    if uid != "1000":
        return False
    if len(parts) == 2:
        gid = parts[1].strip().lower()
        if gid in ("0", "root"):
            return False
    return True


def _check_dockerfile(
    dockerfile_path: Path,
    rel_file: str,
) -> tuple[list[Violation], int]:
    """Validate pinned FROM tags and final non-root USER 1000 in a Dockerfile."""
    if not dockerfile_path.is_file():
        return (
            [
                Violation(
                    code="CONTAINER_MISSING_DOCKERFILE",
                    severity="error",
                    file=rel_file,
                    line=None,
                    message=f"Dockerfile '{rel_file}' was not found.",
                    remediation=(
                        f"Add '{rel_file}' to the workload root or update "
                        "'dockerfile' in geronimo.yaml to point to an existing file."
                    ),
                    example=(
                        "FROM python:3.11.11-slim\n"
                        "USER 1000:1000\n"
                    ),
                )
            ],
            0,
        )

    violations: list[Violation] = []
    passed = 0
    lines = dockerfile_path.read_text(encoding="utf-8").splitlines()

    stages: set[str] = set()
    final_user: tuple[str, int] | None = None
    unpinned_found = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _INSTRUCTION_RE.match(stripped)
        if not match:
            continue
        instruction = match.group(1).upper()
        rest = match.group(2).strip()

        if instruction == "FROM":
            # Reset final USER per build stage so earlier stages do not mask the final stage.
            final_user = None
            target = rest
            while True:
                flag_match = _FROM_FLAG_RE.match(target)
                if not flag_match:
                    break
                target = target[flag_match.end() :].lstrip()

            stage_name: str | None = None
            as_match = _AS_STAGE_RE.search(target)
            if as_match:
                stage_name = as_match.group(1).lower()
                target = target[: as_match.start()].strip()

            image_ref = target.split()[0] if target else ""
            if image_ref and not _is_image_pinned(image_ref, stages):
                unpinned_found = True
                violations.append(
                    Violation(
                        code="CONTAINER_UNPINNED_BASE_IMAGE",
                        severity="error",
                        file=rel_file,
                        line=line_no,
                        message=(
                            f"Base image '{image_ref}' is unpinned or uses ':latest'."
                        ),
                        remediation=(
                            "Pin the base image to an explicit version tag or SHA-256 "
                            "digest instead of omitting the tag or using ':latest'."
                        ),
                        example="FROM python:3.11.11-slim",
                    )
                )

            if stage_name:
                stages.add(stage_name)

        elif instruction == "USER":
            final_user = (rest, line_no)

    if not unpinned_found:
        passed += 1

    if final_user is None:
        violations.append(
            Violation(
                code="CONTAINER_ROOT_USER",
                severity="error",
                file=rel_file,
                line=None,
                message=(
                    "Dockerfile does not specify a non-root 'USER 1000' instruction "
                    "in the final stage."
                ),
                remediation=(
                    "Create a non-root user with UID/GID 1000 and switch to it with "
                    "'USER 1000:1000' before CMD/ENTRYPOINT."
                ),
                example=(
                    "RUN groupadd -g 1000 app && useradd -u 1000 -g 1000 -m app\n"
                    "USER 1000:1000"
                ),
            )
        )
    elif not _is_non_root_uid_1000(final_user[0]):
        user_spec, user_line = final_user
        violations.append(
            Violation(
                code="CONTAINER_ROOT_USER",
                severity="error",
                file=rel_file,
                line=user_line,
                message=(
                    f"Dockerfile runs as 'USER {user_spec}' instead of non-root UID 1000."
                ),
                remediation=(
                    "Change the final USER instruction to UID 1000 (e.g. 'USER 1000:1000')."
                ),
                example="USER 1000:1000",
            )
        )
    else:
        passed += 1

    return violations, passed


def _pattern_matches_required(pattern: str, required: str) -> bool:
    """Return True if a normalized .dockerignore pattern targets ``required``."""
    normalized = pattern.rstrip("/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized in (required, f"**/{required}", f"{required}*", f"**/{required}*")


def _check_dockerignore(workload_dir: Path) -> tuple[list[Violation], int]:
    """Validate that .dockerignore exists and excludes .venv, .git, and .env."""
    dockerignore_path = workload_dir / ".dockerignore"
    if not dockerignore_path.is_file():
        return (
            [
                Violation(
                    code="CONTAINER_MISSING_DOCKERIGNORE",
                    severity="error",
                    file=".dockerignore",
                    line=None,
                    message=".dockerignore file was not found in the workload root.",
                    remediation=(
                        "Create a .dockerignore file that excludes at least "
                        ".venv, .git, and .env from the Docker build context."
                    ),
                    example=".venv\n.git\n.env\n",
                )
            ],
            0,
        )

    excluded = {entry: False for entry in REQUIRED_DOCKERIGNORE_ENTRIES}
    for raw_line in dockerignore_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        is_negated = stripped.startswith("!")
        pattern = stripped[1:].strip() if is_negated else stripped
        if not pattern:
            continue
        for entry in REQUIRED_DOCKERIGNORE_ENTRIES:
            if _pattern_matches_required(pattern, entry):
                excluded[entry] = not is_negated

    missing = [entry for entry in REQUIRED_DOCKERIGNORE_ENTRIES if not excluded[entry]]
    if missing:
        missing_str = ", ".join(missing)
        return (
            [
                Violation(
                    code="CONTAINER_DOCKERIGNORE_INCOMPLETE",
                    severity="error",
                    file=".dockerignore",
                    line=None,
                    message=(
                        f".dockerignore is missing required exclusions: {missing_str}."
                    ),
                    remediation=(
                        f"Add the missing entries ({missing_str}) to .dockerignore "
                        "to keep secrets and local artifacts out of the image."
                    ),
                    example="\n".join(REQUIRED_DOCKERIGNORE_ENTRIES) + "\n",
                )
            ],
            0,
        )

    return [], 1


def validate_container(
    workload_dir: Path,
    manifest: HttpManifest | McpManifest | BatchManifest,
) -> tuple[list[Violation], int]:
    """Run container hygiene checks against Dockerfile and .dockerignore."""
    root = Path(workload_dir)
    df_violations, df_passed = _check_dockerfile(
        root / manifest.dockerfile,
        manifest.dockerfile,
    )
    di_violations, di_passed = _check_dockerignore(root)
    return df_violations + di_violations, df_passed + di_passed
