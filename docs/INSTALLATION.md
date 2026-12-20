# Installation Guide

## Prerequisites

- **Python**: `>=3.11` (developed and tested on Python `3.12`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **OS**: Linux (Ubuntu 24.04 X11 tested) or Windows/macOS with PySide6 support

Installing `uv` (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 1. Base Installation (IDE + OrangeCV, Zero Deep Learning Dependencies)

Clone the repository and create an isolated virtual environment:

```bash
git clone <repository-url>
cd KushakshaAI
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e packages/orangecv -e ".[dev,metrics]"
```

What this installs:
- `orangecv` (`numpy`, `opencv-python-headless`, `PyYAML`, `Pillow`)
- `kushaksha-ide` (`PySide6`, `pyqtgraph`, `psutil`, `pygments`)
- `[metrics]` (`nvidia-ml-py` for optional NVIDIA GPU monitoring)
- `[dev]` (`pytest`, `pytest-qt`, `ruff`, `mypy`, `types-PyYAML`)

> **Why `opencv-python-headless`?** Installing GUI `opencv-python` alongside `PySide6` on Linux X11 can cause bundled Qt plugin (`libqxcb.so`) conflicts. KushakshaAI uses `opencv-python-headless` exclusively.

---

## 2. Optional Deep Learning Extras

KushakshaAI is designed around **user-controlled, optional dependencies**. You do **not** need to install deep learning frameworks into the IDE's own `.venv` unless you want everything in one environment.

You have two options:

### Option A — Use an Existing External Virtual Environment (Recommended)
Keep the KushakshaAI `.venv` lightweight and point the **Environment Manager** inside the IDE to your existing PyTorch / Ultralytics virtual environment. `EnvironmentService` inspects that interpreter via subprocess and runs Training Studio, Inference Laboratory, and Python IDE scripts inside it.

### Option B — Install Optional Extras Directly
Install only the extras you need:

```bash
# YOLO training / prediction / tracking
uv pip install --python .venv/bin/python -e ".[yolo]"

# SAM 3 interactive segmentation backend (via Ultralytics)
uv pip install --python .venv/bin/python -e ".[sam]"

# EasyOCR text recognition
uv pip install --python .venv/bin/python -e ".[ocr]"

# Evaluation DataFrame utilities
uv pip install --python .venv/bin/python -e ".[eval]"

# All optional ML + NVML extras
uv pip install --python .venv/bin/python -e ".[dl-all]"
```

> **Note:** Model checkpoints (e.g. YOLO `.pt` weights or SAM 3 weights) are never downloaded automatically. Supply local checkpoint paths in the respective module UI.

---

## 3. Launching KushakshaAI

```bash
PYTHONPATH="" .venv/bin/kushaksha-ide
```

Or via module execution:
```bash
PYTHONPATH="" .venv/bin/python -m kushaksha_ide
```

> **ROS Users:** `PYTHONPATH=""` prevents host ROS environments (e.g. `/opt/ros/jazzy/...`) from injecting incompatible packages or `pytest` plugins. KushakshaAI also sanitizes `PYTHONPATH` automatically when launching managed subprocesses.
