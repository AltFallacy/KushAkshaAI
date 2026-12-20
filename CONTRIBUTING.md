# Contributing to KushakshaAI

Thank you for your interest in contributing to **KushakshaAI**.

## Development Setup

KushakshaAI uses a monorepo layout with:
- `packages/orangecv/` — standalone, toolkit-agnostic Computer Vision library (`orangecv`)
- `src/kushaksha_ide/` — PySide6 desktop IDE shell and modules

```bash
git clone <repository-url>
cd KushakshaAI
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e packages/orangecv -e ".[dev,metrics]"
```

> **Note for ROS users:** If your shell exports a ROS `PYTHONPATH` (for example `/opt/ros/jazzy/...`), clear it when running tests or tools so ROS `pytest` plugins do not interfere:
> ```bash
> PYTHONPATH="" QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
> ```

## Architectural Boundaries

Please preserve these invariants in all pull requests:
1. **`orangecv` must remain GUI-independent:** Never import `PySide6`, `PyQt5`, `PyQt6`, or `pygame` inside `packages/orangecv/`.
2. **Core stays lightweight:** Do not add mandatory dependencies on `torch`, `ultralytics`, `easyocr`, or `nvidia-ml-py` to the base IDE or `orangecv` core.
3. **Zero-import startup:** `CapabilityRegistry` and startup paths must not import heavyweight ML packages just to check availability.
4. **No silent overwrites or auto-downloads:** Annotation saves and destructive dataset operations require explicit user confirmation or opt-in; never auto-download model checkpoints.

## Code Quality & Verification

Run formatting, linting, type checking, and the test suite before submitting changes:

```bash
PYTHONPATH="" .venv/bin/ruff format --check packages src tests
PYTHONPATH="" .venv/bin/ruff check packages src tests
PYTHONPATH="" .venv/bin/mypy packages/orangecv/src src
PYTHONPATH="" QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```

## Reporting Bugs & Suggesting Improvements

- Include your OS, Python version, active environment packages, and exact steps to reproduce.
- For UI issues, include whether you are running Dark or Light theme and your display server (X11/Wayland).
- For feature proposals, explain which module (`orangecv` or `kushaksha_ide`) owns the change and whether any new optional dependencies are required.
