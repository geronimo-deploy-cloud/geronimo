"""Main CLI entrypoint for Geronimo.

This module provides the primary CLI interface using Typer.
"""

import json
from pathlib import Path
import sys
from typing import cast

import typer
from rich.console import Console
from rich.panel import Panel

from geronimo import __version__
from geronimo.cli.auth_cmd import auth_app
from geronimo.cli.keys_cmd import keys_app
from geronimo.cli.runner import run_build_dry_run, run_dev
from geronimo.cli.scaffold import WorkloadType, scaffold_workload
from geronimo.contracts import ManifestValidationError
from geronimo.sensors import SensorInfraError, ValidationReport, run_validation

# Create the main Typer app
app = typer.Typer(
    name="geronimo",
    help="Geronimo AI agent harness CLI",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

# Console for rich output
console = Console()


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(
            Panel.fit(
                f"[bold blue]Geronimo[/bold blue] v{__version__}\n"
                "[dim]AI Agent Harness[/dim]",
                border_style="blue",
            )
        )
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None,
        "--version",
        "-v",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """Geronimo - AI Agent Harness CLI."""
    pass


@app.command()
def init(
    workload_type: str = typer.Argument(
        ...,
        metavar="TYPE",
        help="Workload type: http, batch, mcp, or spa.",
    ),
    name: str = typer.Argument(
        ...,
        help="Workload name (lowercase letters, digits, hyphens).",
    ),
    output: Path = typer.Option(
        Path("."),
        "--output",
        "-o",
        help="Parent directory where <name> will be created.",
    ),
) -> None:
    """Scaffold a new workload from a starter template."""
    try:
        target = scaffold_workload(
            cast(WorkloadType, workload_type),
            name,
            output,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel.fit(
            f"[bold green]✓ Created {workload_type} workload '{name}'[/bold green]\n"
            f"Path: [cyan]{target}[/cyan]",
            border_style="green",
        )
    )


@app.command()
def dev(
    path: Path = typer.Option(
        Path("."),
        "--path",
        "-p",
        help="Path to the workload directory containing geronimo.yaml.",
    ),
) -> None:
    """Run a workload locally using settings from geronimo.yaml."""
    try:
        rc = run_dev(path)
    except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    if rc != 0:
        raise typer.Exit(code=rc)


@app.command()
def build(
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run a local build without pushing artifacts.",
    ),
    path: Path = typer.Option(
        Path("."),
        "--path",
        "-p",
        help="Path to the workload directory containing geronimo.yaml.",
    ),
) -> None:
    """Build a workload locally (use --dry-run to verify without pushing)."""
    if not dry_run:
        console.print(
            "[bold red]Error:[/bold red] Only --dry-run is currently supported. "
            "Run: geronimo build --dry-run"
        )
        raise typer.Exit(code=1)
    try:
        rc = run_build_dry_run(path)
    except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    if rc != 0:
        raise typer.Exit(code=rc)


def _render_validation_text(report: ValidationReport) -> None:
    """Render a human-readable validation report using Rich."""
    if report.status == "passed":
        console.print(
            Panel.fit(
                f"[bold green]✓ Validation passed[/bold green]\n"
                f"Workload: [cyan]{report.workload}[/cyan] ({report.type})\n"
                f"Checks: {report.passed} passed, {report.failed} failed\n"
                f"Hash: [dim]{report.validation_hash}[/dim]",
                border_style="green",
            )
        )
        return

    console.print(
        Panel.fit(
            f"[bold red]✗ Validation failed[/bold red]\n"
            f"Workload: [cyan]{report.workload}[/cyan] ({report.type})\n"
            f"Checks: {report.passed} passed, {report.failed} failed",
            border_style="red",
        )
    )
    for violation in report.violations:
        location = (
            f"{violation.file}:{violation.line}"
            if violation.line is not None
            else violation.file
        )
        color = "red" if violation.severity == "error" else "yellow"
        console.print(
            f"\n[{color}][{violation.severity.upper()}][/{color}] "
            f"[bold]{violation.code}[/bold] ({location})"
        )
        console.print(f"  {violation.message}")
        console.print(f"  [bold]Remediation:[/bold] {violation.remediation}")
        if violation.example:
            console.print(f"  [dim]Example:[/dim]\n{violation.example.rstrip()}")


@app.command()
def validate(
    path: Path = typer.Option(
        Path("."),
        "--path",
        "-p",
        help="Path to the workload directory containing geronimo.yaml.",
    ),
    output_format: str = typer.Option(
        "text",
        "--format",
        "-f",
        help="Output format: json or text.",
    ),
    runtime: bool = typer.Option(
        False,
        "--runtime/--no-runtime",
        help="Run Docker runtime contract probes after static checks pass.",
    ),
) -> None:
    """Run static validation sensors (and optional runtime probes) against a workload."""
    if output_format not in ("json", "text"):
        err_msg = f"Unsupported format '{output_format}'. Expected 'json' or 'text'."
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {err_msg}")
        raise typer.Exit(code=1)

    try:
        report = run_validation(path, runtime=runtime)
    except SensorInfraError as exc:
        if output_format == "json":
            sys.stdout.write(
                json.dumps({"status": "infra_error", "message": str(exc)}, indent=2)
                + "\n"
            )
        else:
            Console(stderr=True).print(f"[bold red]Infra Error:[/bold red] {exc}")
        raise typer.Exit(code=2)

    if output_format == "json":
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        _render_validation_text(report)

    raise typer.Exit(code=0 if report.status == "passed" else 1)


@app.command()
def mcp() -> None:
    """Start the Geronimo Cloud FastMCP server over stdio."""
    from geronimo.mcp_server.server import mcp as mcp_server

    mcp_server.run(transport="stdio")


app.add_typer(keys_app, name="keys")
app.add_typer(auth_app, name="auth")


if __name__ == "__main__":
    app()
