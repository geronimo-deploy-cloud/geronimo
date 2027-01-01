"""Main CLI entrypoint for Geronimo.

This module provides the primary CLI interface using Typer.
"""

from pathlib import Path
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


app.add_typer(keys_app, name="keys")
app.add_typer(auth_app, name="auth")


if __name__ == "__main__":
    app()
