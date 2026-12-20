# SPDX-License-Identifier: Apache-2.0

"""Python Environment & Dependency Manager (read-only scanning + uv venv creation)."""

from .env_scanner import EnvReport, discover_environments, inspect_environment
from .env_widget import EnvManagerWidget

__all__ = [
    "EnvManagerWidget",
    "EnvReport",
    "discover_environments",
    "inspect_environment",
]
