"""Deployment targets for Geronimo Cloud."""

from geronimo.deploy.config import DeploymentConfig


def get_available_targets() -> list[str]:
    """Get list of available deployment targets.

    Returns:
        List of target names (gdc)
    """
    return ["gdc"]


def deploy(config: DeploymentConfig, component: str | None = None, wait: bool = True) -> dict:
    """Deploy infrastructure to Geronimo Cloud.

    Args:
        config: Deployment configuration
        component: Optional component to deploy (artifacts, serving, batch)
                   If None, deploys all configured components
        wait: Whether to wait for deployment completion

    Returns:
        Dict with deployment outputs (URLs, resource IDs, etc.)

    Raises:
        ValueError: If config.target is not "gdc"
    """
    if config.target == "gdc":
        from geronimo.gdc import GeronimoCloudTarget
        target = GeronimoCloudTarget(config)
        return target.deploy(component, wait=wait)
    else:
        raise ValueError(f"Unsupported target: '{config.target}'. Only 'gdc' is supported.")


def destroy(config: DeploymentConfig) -> dict:
    """Destroy deployed infrastructure.

    Args:
        config: Deployment configuration

    Returns:
        Dict with destruction summary

    Raises:
        ValueError: If config.target is not "gdc"
    """
    if config.target == "gdc":
        from geronimo.gdc import GeronimoCloudTarget
        target = GeronimoCloudTarget(config)
        return target.destroy()
    else:
        raise ValueError(f"Unsupported target: '{config.target}'. Only 'gdc' is supported.")
