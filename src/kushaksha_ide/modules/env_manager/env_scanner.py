# SPDX-License-Identifier: Apache-2.0

"""Read-only Python environment discovery and conflict diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from kushaksha_ide.core.environment_service import KEY_PACKAGES, analyze_package_conflicts
from kushaksha_ide.core.jobs import sanitize_env


@dataclass(slots=True)
class EnvReport:
    interpreter: str
    label: str
    python_version: str = "unknown"
    packages: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def find_uv() -> str | None:
    return shutil.which("uv")


def discover_environments(extra_search_roots: list[Path] | None = None) -> list[Path]:
    """Discover candidate Python interpreters (current venv, system Python, nearby venvs)."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        if path.is_file():
            # Preserve venv symlinks! Resolving `.venv/bin/python` -> `/usr/bin/python3.12`
            # drops pyvenv.cfg detection and inspects system Python instead of the venv.
            normalized = os.path.abspath(str(path))
            if normalized not in seen:
                seen.add(normalized)
                candidates.append(Path(normalized))

    _add(Path(sys.executable))
    sys_py = shutil.which("python3")
    if sys_py:
        _add(Path(sys_py))

    for root in extra_search_roots or []:
        if not root.is_dir():
            continue
        for cfg in root.glob("*/pyvenv.cfg"):
            _add(cfg.parent / "bin" / "python")
            _add(cfg.parent / "Scripts" / "python.exe")
        for cfg in root.glob("*/*/pyvenv.cfg"):
            _add(cfg.parent / "bin" / "python")
            _add(cfg.parent / "Scripts" / "python.exe")

    return candidates


def inspect_environment(interpreter: str | Path) -> EnvReport:
    """Inspect packages via isolated read-only subprocess (never imports DL/GUI libs)."""
    exe = Path(interpreter)
    label = exe.parent.parent.name if exe.parent.name in ("bin", "Scripts") else exe.name
    if not exe.is_file():
        return EnvReport(interpreter=str(exe), label=label, error="Interpreter not found")

    script = (
        "import importlib.metadata as md, json, sys; "
        f"keys = {list(KEY_PACKAGES)!r}; "
        "pkgs = {}; "
        "\nfor k in keys:\n"
        "  try: pkgs[k] = md.version(k)\n"
        "  except md.PackageNotFoundError: pass\n"
        "print(json.dumps({'py': sys.version.split()[0], 'pkgs': pkgs}))"
    )
    try:
        proc = subprocess.run(
            [str(exe), "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
            env=sanitize_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return EnvReport(interpreter=str(exe), label=label, error=str(exc))

    if proc.returncode != 0:
        return EnvReport(
            interpreter=str(exe),
            label=label,
            error=(proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}",
        )

    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        return EnvReport(interpreter=str(exe), label=label, error=f"Invalid probe output: {exc}")

    pkgs = {str(k): str(v) for k, v in payload.get("pkgs", {}).items()}
    warnings = analyze_package_conflicts(pkgs, host_pythonpath=os.environ.get("PYTHONPATH", ""))
    return EnvReport(
        interpreter=str(exe),
        label=label,
        python_version=str(payload.get("py", "unknown")),
        packages=pkgs,
        warnings=warnings,
    )
