"""Geronimo Deploy Module.

This module provides the necessary tooling to deploy applications to Geronimo Cloud.
It manages the Geronimo Cloud managed service for infrastructure and deployments.

It allows you to:
- Define infrastructure resources and deploy entire stacks with a single Python command
- Manage deployment state and targeted environments (dev/stage/prod)
- Destroy resources when no longer needed
"""

from geronimo.deploy.config import DeploymentConfig
from geronimo.deploy.targets import deploy, destroy, get_available_targets
from geronimo.deploy.protocol import DeploymentTarget, DeploymentInfo, DeploymentStatus

__all__ = [
    "DeploymentConfig",
    "deploy",
    "destroy",
    "get_available_targets",
    "DeploymentTarget",
    "DeploymentInfo",
    "DeploymentStatus",
]

__docformat__ = "google"
