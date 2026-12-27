"""Main CLI entrypoint for Geronimo.

This module provides the primary CLI interface using Typer.
"""

import typer
from rich.console import Console
from rich.panel import Panel

from geronimo import __version__

# Create the main Typer app
app = typer.Typer(
    name="geronimo",
    help="MLOps deployment platform - automate ML model deployments to Geronimo Cloud",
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
                "[dim]MLOps Deployment Platform[/dim]",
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
    """Geronimo - Automate ML model deployments to Geronimo Cloud.

    Generate production-ready Docker and project scaffolding
    for your ML models with industry best practices built-in.
    """
    pass


# ============================================================================
# INIT Command
# ============================================================================


@app.command()
def init(
    name: str = typer.Option(
        None,
        "--name",
        "-n",
        prompt="Project name",
        help="Name of the ML project.",
    ),
    framework: str = typer.Option(
        "sklearn",
        "--framework",
        "-f",
        help="ML framework (sklearn, pytorch, tensorflow).",
    ),
    template: str = typer.Option(
        "realtime",
        "--template",
        "-t",
        help="Project type: 'realtime' (API endpoints) or 'batch' (pipelines).",
    ),
    output_dir: str = typer.Option(
        ".",
        "--output",
        "-o",
        help="Output directory for the project.",
    ),
) -> None:
    """Initialize a new ML deployment project.

    Scaffolds a complete ML project with Geronimo SDK:

    Templates:
    - realtime: FastAPI endpoints with Endpoint class
    - batch: Metaflow pipelines with BatchPipeline class
    """
    from geronimo.generators.project import ProjectGenerator

    # Validate template
    valid_templates = {"realtime", "batch"}
    if template not in valid_templates:
        console.print(f"[bold red]Error:[/bold red] Invalid template '{template}'. Choose from: {valid_templates}")
        raise typer.Exit(code=1)

    console.print(f"\n[bold blue]Initializing project:[/bold blue] {name}")
    console.print(f"  Template: [cyan]{template}[/cyan]")

    generator = ProjectGenerator(
        project_name=name,
        framework=framework,
        output_dir=output_dir,
        template=template,
    )

    try:
        generator.generate()

        # SDK scaffolding is now handled by ProjectGenerator.generate()
        # which creates sdk/endpoint.py, sdk/pipeline.py, app.py, flow.py, etc.

        next_steps = [
            f"cd {name}",
            "uv sync",
        ]
        if template == "realtime":
            next_steps.append(f"uvicorn {name.replace('-', '_')}.app:app --reload  # Run API server")
        if template == "batch":
            next_steps.append(f"python -m {name.replace('-', '_')}.flow run  # Run batch pipeline")

        console.print(
            Panel.fit(
                f"[bold green]✓ Project '{name}' created successfully![/bold green]\n\n"
                f"Template: [cyan]{template}[/cyan]\n\n"
                f"Next steps:\n" + "\n".join(f"  {i+1}. {step}" for i, step in enumerate(next_steps)),
                border_style="green",
            )
        )
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


# ============================================================================
# GENERATE Command Group
# ============================================================================

generate_app = typer.Typer(
    name="generate",
    help="Generate deployment artifacts (Docker).",
    no_args_is_help=True,
)
app.add_typer(generate_app, name="generate")

# Import and register keys CLI
from geronimo.cli.keys_cmd import keys_app
app.add_typer(keys_app, name="keys")

# Import and register auth CLI
from geronimo.cli.auth_cmd import auth_app
app.add_typer(auth_app, name="auth")

# Import and register config CLI
from geronimo.cli.config_cmd import config_app
app.add_typer(config_app, name="config")


@generate_app.command("dockerfile")
def generate_dockerfile(
    config_path: str = typer.Option(
        "geronimo.yaml",
        "--config",
        "-c",
        help="Path to geronimo.yaml configuration file.",
    ),
    output_path: str = typer.Option(
        "Dockerfile",
        "--output",
        "-o",
        help="Output path for Dockerfile.",
    ),
) -> None:
    """Generate an optimized Dockerfile for ML serving.

    Creates a multi-stage Dockerfile with:
    - UV for fast dependency installation
    - Non-root user for security
    - Proper signal handling for graceful shutdown
    """
    from geronimo.config.loader import load_config
    from geronimo.generators.docker import DockerGenerator

    console.print("\n[bold blue]Generating Dockerfile...[/bold blue]")

    try:
        config = load_config(config_path)
        generator = DockerGenerator(config=config, output_path=output_path)
        generator.generate()

        console.print(f"[green]✓ Generated Dockerfile:[/green] {output_path}")

    except FileNotFoundError:
        console.print(
            f"[bold red]Error:[/bold red] Config file not found: {config_path}"
        )
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


# ============================================================================
# VALIDATE Command
# ============================================================================


@app.command()
def validate(
    config_path: str = typer.Option(
        "geronimo.yaml",
        "--config",
        "-c",
        help="Path to geronimo.yaml configuration file.",
    ),
) -> None:
    """Validate project configuration against deployment rules.

    Checks configuration for:
    - Required fields
    - Valid resource specifications
    - Compliance with deployment policies
    """
    from geronimo.config.loader import load_config
    from geronimo.validation.engine import ValidationEngine

    console.print("\n[bold blue]Validating configuration...[/bold blue]")

    try:
        config = load_config(config_path)
        engine = ValidationEngine()
        results = engine.validate(config)

        if results.is_valid:
            console.print(
                Panel.fit(
                    "[bold green]✓ Configuration is valid![/bold green]\n"
                    f"Checked {results.rules_checked} rules.",
                    border_style="green",
                )
            )
        else:
            console.print("[bold red]✗ Validation failed:[/bold red]")
            for error in results.errors:
                console.print(f"  [red]•[/red] {error}")
            raise typer.Exit(code=1)

    except FileNotFoundError:
        console.print(
            f"[bold red]Error:[/bold red] Config file not found: {config_path}"
        )
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


# NOTE: 'monitor' command removed - feature being redesigned



# ============================================================================
# DEPLOY Command Group
# ============================================================================

deploy_app = typer.Typer(
    name="deploy",
    help="Deploy infrastructure to Geronimo Cloud.",
    no_args_is_help=True,
)
app.add_typer(deploy_app, name="deploy")


@deploy_app.command("up")
def deploy_up(
    project: str = typer.Option(
        ...,
        "--project",
        "-p",
        help="Project name.",
    ),
    region: str = typer.Option(
        "us-east-1",
        "--region",
        "-r",
        help="Cloud region.",
    ),
    component: str = typer.Option(
        None,
        "--component",
        "-c",
        help="Specific component to deploy (artifacts, serving, batch).",
    ),
    wait: bool = typer.Option(
        True,
        "--wait/--no-wait",
        help="Wait for deployment to complete.",
    ),
) -> None:
    """Deploy infrastructure to Geronimo Cloud.

    Examples:
        geronimo deploy up --project iris
        geronimo deploy up --project iris --component artifacts
    """
    from geronimo.gdc.target import GeronimoCloudTarget

    console.print(f"\n[bold blue]Deploying {project} to Geronimo Cloud...[/bold blue]")

    try:
        result = GeronimoCloudTarget(project=project, region=region).deploy(
            component=component,
            wait=wait,
        )

        console.print(
            Panel(
                f"[green]✓ Deployment complete![/green]\n\n"
                f"Outputs:\n" + "\n".join(f"  {k}: {v}" for k, v in result.get("outputs", {}).items()),
                title="Deployment Success",
                border_style="green",
            )
        )

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@deploy_app.command("destroy")
def deploy_destroy(
    project: str = typer.Option(
        ...,
        "--project",
        "-p",
        help="Project name.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Skip confirmation prompt.",
    ),
    purge_db: bool = typer.Option(
        False,
        "--purge-db",
        help="Permanently delete the project's transactional database.",
    ),
) -> None:
    """Destroy deployed infrastructure.
    
    Removes all resources created by 'deploy up'.
    """
    if not force:
        prompt = f"Destroy all resources for {project}?"
        if purge_db:
            prompt = (
                f"Destroy all resources and permanently delete the database for {project}?"
            )
        confirm = typer.confirm(prompt)
        if not confirm:
            console.print("[yellow]Aborted.[/yellow]")
            raise typer.Exit()

    console.print(f"\n[bold red]Destroying {project}...[/bold red]")

    try:
        from geronimo.gdc.target import GeronimoCloudTarget

        GeronimoCloudTarget(project=project).destroy(purge_db=purge_db)

        console.print("[green]✓ Resources destroyed.[/green]")
        
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@deploy_app.command("status")
def deploy_status(
    deployment_id: str = typer.Option(
        ...,
        "--deployment-id",
        "-d",
        help="Deployment ID.",
    ),
) -> None:
    """Get deployment status."""
    from geronimo.gdc.client import GeronimoCloudClient
    
    client = GeronimoCloudClient()
    try:
        status_data = client.get_status(deployment_id)
        console.print(f"[bold blue]Status for {deployment_id}:[/bold blue] {status_data.get('status')}")
        database = status_data.get("database")
        if isinstance(database, dict):
            extensions = database.get("extensions") or []
            console.print("[bold blue]Database:[/bold blue]")
            console.print(f"  Transactional: {database.get('transactional_status')}")
            if database.get("provider"):
                console.print(f"  Provider: {database['provider']}")
            ext_display = ", ".join(extensions) if extensions else "none"
            console.print(f"  Extensions: {ext_display}")
            analytical_bound = "yes" if database.get("analytical_bound") else "no"
            console.print(f"  Analytical bound: {analytical_bound}")
        if 'error' in status_data and status_data['error']:
            console.print(f"[red]Error:[/red] {status_data['error']}")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@deploy_app.command("logs")
def deploy_logs(
    deployment_id: str = typer.Option(
        ...,
        "--deployment-id",
        "-d",
        help="Deployment ID.",
    ),
) -> None:
    """Get deployment logs."""
    from geronimo.gdc.client import GeronimoCloudClient
    
    client = GeronimoCloudClient()
    try:
        logs = client.get_logs(deployment_id)
        console.print(f"[bold blue]Logs for {deployment_id}:[/bold blue]")
        console.print(logs)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


# NOTE: 'import' command removed - feature being redesigned


if __name__ == "__main__":
    app()

