"""Main CLI entrypoint for Geronimo.

This module provides the primary CLI interface using Typer.
"""

import typer
from rich.console import Console
from rich.panel import Panel

from geronimo import __version__
from geronimo.cli.auth_cmd import auth_app
from geronimo.cli.keys_cmd import keys_app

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


app.add_typer(keys_app, name="keys")
app.add_typer(auth_app, name="auth")


if __name__ == "__main__":
    app()
