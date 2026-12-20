<div align="center">

<img src="docs/assets/logo.png" alt="KushakshaAI Logo" width="160" />

# KushakshaAI

**See. Understand. Build.**

*A computer vision workspace designed to make visual computing accessible, understandable, and practical — from a first experiment with an image to advanced computer vision development.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-FF7A00?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6-FF9D42?style=flat-square&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![OpenCV](https://img.shields.io/badge/CV-OpenCV%20Headless-1C1F26?style=flat-square&logo=opencv&logoColor=FF7A00)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-FF7A00?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-75%20Passing-2ECC71?style=flat-square)](#15-testing-and-development)

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Why KushakshaAI Exists](#2-why-kushakshaai-exists)
3. [What Can You Do With It?](#3-what-can-you-do-with-it)
4. [Who Is It For?](#4-who-is-it-for)
5. [Feature Overview](#5-feature-overview)
6. [Module Descriptions](#6-module-descriptions)
7. [OrangeCV — Standalone Library](#7-orangecv--standalone-library)
8. [Architecture Overview](#8-architecture-overview)
9. [Technology Stack](#9-technology-stack)
10. [Installation and Setup](#10-installation-and-setup)
11. [Getting Started](#11-getting-started)
12. [Screenshots and Demonstration](#12-screenshots-and-demonstration)
13. [Current Implementation Status](#13-current-implementation-status)
14. [Roadmap](#14-roadmap)
15. [Testing and Development](#15-testing-and-development)
16. [Contributing](#16-contributing)
17. [License and Acknowledgements](#17-license-and-acknowledgements)

---

## 1. Introduction

**Computer vision should be something people can explore and understand, not something they need to spend days configuring before they can even begin.**

KushakshaAI is a modular desktop workspace built with **Python** and **PySide6** that brings together visual experimentation, learning, dataset work, model training, inference inspection, and Python scripting under one roof. Its philosophy is simple:

### **See. Understand. Build.**

- **See:** Load an image, a video, or a pretrained model and make visual data and predictions immediately visible.
- **Understand:** Inspect bounding boxes, confidence scores, tracking consistency, class distributions, and image-processing stages instead of treating computer vision as a black box.
- **Build:** Move at your own pace from quick experiments to organized datasets, custom scripts, trained models, and reusable Python code powered by **OrangeCV**.

KushakshaAI provides that starting point while remaining open and capable enough to grow with its users—without locking you into a rigid pipeline or forcing heavy deep-learning installs up front.

---

## 2. Why KushakshaAI Exists

For someone curious about computer vision, getting to the first meaningful result often means wrestling with:

- Setting up Python virtual environments and resolving conflicting OpenCV, Qt, and CUDA packages.
- Writing boilerplate just to load an image, run a detector, draw boxes, or scrub through a video.
- Jumping between disconnected scripts and tools to inspect labels, check dataset health, train a model, and review where predictions fail.
- Treating model outputs as opaque numbers rather than something you can see frame by frame.

KushakshaAI reduces that friction by connecting these capabilities in a single local workspace—while letting you keep full control over which Python environments, libraries, and models you install and use. It does not try to replace mature general-purpose editors like VS Code; it focuses specifically on making visual computing approachable and transparent.

---

## 3. What Can You Do With It?

You can pick up any single task without configuring the rest of the platform:

- **Load an image and experiment with it:** Stack OpenCV transformations in the CV Playground, adjust parameters interactively, see original vs. processed output side by side, and export clean Python code.
- **Run a pretrained YOLO model and understand its predictions:** Point Inference Lab at a local `.pt` model and an image, folder, or `.mp4` video, then scrub frame by frame through annotated boxes, confidence scores, and tracking IDs.
- **Explore bounding boxes, polygons, and classes:** Inspect or draw annotations manually in Annotation Studio with a fully customizable class schema and undo/redo history.
- **Audit and organize datasets:** Check tens of thousands of images for missing/orphan labels, malformed coordinates, corrupt files, class imbalance, and exact duplicates—then split, filter, remap, merge, or convert between YOLO and COCO JSON.
- **Train models transparently:** Configure Ultralytics operations (`train`, `val`, `predict`, `export`) across 8 structured groups, inspect the exact effective arguments before running, and monitor real training logs and GPU telemetry.
- **Write and run Python code directly:** Open a workspace on Home and immediately browse, edit, save, and run `.py` and project config files inside the selected Python interpreter.
- **Use OrangeCV outside the GUI:** Import `orangecv` in your own scripts, notebooks, or CI jobs with zero PySide6 dependency.

---

## 4. Who Is It For?

### Beginners and Learners
You do **not** need PyTorch, CUDA, or prior ML tooling knowledge just to start exploring:
- Open **CV Playground** to see how grayscale, gamma correction, blur, edge detection, and adaptive thresholding affect an image in real time—then click **Export to Python IDE** to read the exact Python code behind it.
- Open **Annotation Studio** to understand how bounding boxes, polygons, and YOLO labels map onto pixels.
- Open **Dataset Manager** to visualize class distributions and spot bad labels before training ever starts.
- When you are ready to run a pretrained model, point **Environments** at an existing PyTorch/Ultralytics virtual environment and inspect detections visually in **Inference Lab**.

### Developers and Researchers
Experienced users keep full control over environments, code, and experiments:
- Keep the IDE's own `.venv` lightweight and switch between external virtual environments (`uv`, `venv`, system Python) from **Environment Manager** without restarting the app.
- Execute Python scripts, custom training loops, and Ultralytics CLI/evaluation jobs inside the selected interpreter with ROS `PYTHONPATH` sanitization.
- Inspect effective YOLO hyperparameters reconciled against the installed Ultralytics `cfg/default.yaml` (unsupported parameters are flagged, never silently dropped).
- Audit datasets with reproducible seeded, stratified, and group-aware splits, plus SHA-256 duplicate scanning and bidirectional YOLO ↔ COCO JSON conversion.
- Monitor real CPU, RAM, and NVML NVIDIA GPU metrics (VRAM, utilisation, temperature, power, active processes) alongside real training outputs.
- Build standalone headless applications on top of **`orangecv`**.

---

## 5. Feature Overview

| Capability | Requires PyTorch / GPU? | Core Value |
| :--- | :---: | :--- |
| **CV Playground** | No | Interactive 14-stage OpenCV/OrangeCV pipeline builder with side-by-side preview & Python export |
| **Python IDE** | No | Workspace file explorer, multi-tab syntax-highlighted editor, selected-venv script runner |
| **Annotation Studio** | No *(optional YOLO / SAM 3)* | `QGraphicsView` bbox/polygon editor, undo/redo, custom Class Manager, explicit save |
| **Dataset Manager** | No | Health audit, class charts, paged preview, stratified/group split, copy/move, merge, remap, COCO |
| **Environment Manager** | No | Venv discovery, conflict detection (OpenCV/Qt/Pygame/ROS), live sync, runtime CUDA verification |
| **Hardware Monitor** | Optional (`[metrics]`) | Real-time CPU/RAM + NVML GPU telemetry and active GPU process list |
| **Training Studio** | Yes *(external venv supported)* | 8-group YOLO config (`train`/`val`/`predict`/`export`), custom script runner, live logs |
| **Inference Lab** | Yes *(external venv supported)* | External-venv evaluation, **in-app annotated video/image player**, P/R/F1, failure browser |
| **OrangeCV Library** | No *(optional ML extras)* | Standalone headless Python CV library (`import orangecv as ocv`) with zero Qt dependency |

---

## 6. Module Descriptions

Each module is **independently usable** and lazy-loaded on first visit. There is no mandatory sequence you must follow—jump straight into the tool that matches your question today.

### Home Dashboard & Workspaces
The central starting point for creating, opening, and restoring project workspaces (`kushaksha.workspace.json`), jumping straight into the Python IDE, and checking zero-import capability detection (`AVAILABLE`, `INSTALLED`, `DETECTED`, `NEEDS CONFIG`, `UNAVAILABLE`) for the currently selected Python environment.

### CV Playground
Experiment with 14 pure OpenCV/OrangeCV image-processing stages (`Grayscale`, `Gamma Correction`, `Gaussian Blur`, `Canny Edges`, `Adaptive Threshold`, morphological ops, and more) with dynamic parameter controls, original-vs-processed preview, per-stage timing, and one-click **Export to Python IDE**. Runs completely without PyTorch.

### Python IDE
Bound directly to the active workspace opened on Home. Includes a `QTreeView` workspace file explorer (Refresh, `+File`, `+Dir`, `Rename`, `Delete` with confirmation), multi-tab editing for `.py`, `.json`, `.yaml`, `.yml`, `.toml`, `.md`, and `.txt` files, line numbers, Python syntax highlighting, dirty `*` indicators, Save/Save All prompts before switching workspaces, and script execution in the selected Python interpreter with workspace-rooted working directory.

### Annotation Studio
Built on Qt's `QGraphicsView`/`QGraphicsScene` with zoom/pan, bounding-box (`R`) and polygon (`P`) tools, `QUndoStack` undo/redo, a taxonomy-independent **Class Manager** (custom IDs, names, colors, `data.yaml` import, JSON schemas), YOLO detection/segmentation label I/O with atomic writes, explicit **Save / Save All** (autosave OFF by default), and optional lazy **AI Assist** panels for YOLO and SAM 3.

### Dataset Manager
Inspect and transform YOLO and COCO datasets with zero deep-learning dependencies. Runs health audits across large datasets (missing/orphan labels, empty/malformed lines, invalid class IDs, corrupt images, format and dimension distributions), scans for exact SHA-256 duplicates, renders `pyqtgraph` class distributions, provides a paged (50/page) lazy image+annotation preview browser, and supports seeded/stratified/group-aware splitting with cancellation, explicit Copy vs. Move matched pairs (with confirmation), merging, class filtering, class remapping/removal, stem deletion, and YOLO ↔ COCO JSON conversion.

### Training Studio
Supports Ultralytics `train`, `val`, `predict`, and `export` across `detect`, `segment`, `pose`, `obb`, and `classify` tasks, plus a custom Python script mode. Parameters are organized into 8 collapsible groups (*Basic*, *Model and Dataset*, *Optimisation*, *Augmentation*, *Validation*, *Hardware and Runtime*, *Advanced*, *Export/Deployment*), reconciled dynamically against the selected environment's installed Ultralytics `cfg/default.yaml`, with Save/Load (YAML/JSON), Duplicate, Compare, Reset, and **Inspect Effective Args**. Live loss/mAP plots consume real callback/log metrics only.

### Inference & Evaluation Laboratory
Accepts image folders, single images (`.png`, `.jpg`, etc.), or videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), and executes `orangecv.evaluation.cli` directly inside the **selected external Python environment** (so the IDE `.venv` stays lightweight). Computes overall/per-class Precision, Recall, F1, temporal stability (`ObjectTracker`), and failure events with a double-clickable **Failure Browser** that jumps into Annotation Studio. Includes a built-in **`Video / Inference Preview`** player (Play/Pause, Stop, frame scrubber, FPS control) to view annotated predictions right inside the app.

### Environment Manager
Discovers local virtual environments (including `uv` environments) while preserving symlinks (`os.path.abspath`), flags conflicting wheels (`opencv-python` vs. `opencv-python-headless`, `PyQt5`/`PyQt6` alongside `PySide6`, legacy `pygame`, host ROS `PYTHONPATH`), creates new `uv` environments, runs explicit **Verify Imports & CUDA** checks asynchronously, and propagates interpreter changes live to the status bar, capability registry, and open modules.

### Hardware Monitor & Settings
Real-time CPU and RAM tracking via `psutil` paired with optional NVIDIA NVML telemetry (`nvidia-ml-py`) displaying GPU utilisation, VRAM, temperature, power draw, driver info, and active GPU processes—falling back gracefully on CPU-only machines. **Settings** manages dark/light theme, active interpreter, polling interval, explicit-save defaults, discard confirmation, and optional local SAM 3 checkpoint path.

---

## 7. OrangeCV — Standalone Library

[`orangecv`](packages/orangecv) is an independent, headless Python computer-vision library created alongside KushakshaAI. It has **zero dependency on PySide6, PyQt, or Pygame**, and requires no deep-learning frameworks for its core modules.

```python
import orangecv as ocv
```

| Subpackage | Key Exported Capabilities |
| :--- | :--- |
| `orangecv.core` | Image I/O (`read_image`, `write_image`, `validate_image`, `get_image_metadata`), ops (`resize`, `letterbox`, `crop`, `rotate`, `flip`, `blur`, `gaussian_blur`, `median_blur`, `bilateral_filter`, `threshold`, `adaptive_threshold`, `morphology`, `canny_edges`, `sobel_edges`), color (`bgr_to_rgb`, `bgr_to_gray`, `bgr_to_hsv`, `bgr_to_lab`, `hsv_mask`, `apply_gamma`, `adjust_brightness_contrast`), drawing (`draw_bbox`, `draw_polygon`, `draw_circle`, `draw_line`, `draw_keypoints`, `draw_mask_overlay`, `draw_text`), geometry (`BBox`, `Polygon`, `CameraIntrinsics`, `CameraExtrinsics`, `compute_iou`, `mask_to_bbox`, `mask_to_polygons`, `polygon_area`, `polygon_simplify`, `transform_points`) |
| `orangecv.features` | `find_contours`, `detect_keypoints`, `compute_descriptors`, `match_features` |
| `orangecv.stereo` | `StereoCalibration`, `StereoRectifier`, `compute_disparity_sgbm`, `disparity_to_depth`, `reproject_to_point_cloud` |
| `orangecv.media` | `ImageFolderSource`, `SingleImageSource`, `VideoSource`, `open_media_source`, `VideoWriterContext` |
| `orangecv.annotation` | `load_yolo_labels`, `save_yolo_labels`, `AnnotationStore`, `merge_annotations`, `load_class_schema_from_yaml`, `save_class_schema`, `load_taxonomy_map`, `save_taxonomy_map` |
| `orangecv.datasets` | `create_dataset_structure`, `validate_dataset`, `reorganize_dataset_split`, `conditional_sample_copy`, `copy_images_and_labels`, `move_images_and_labels`, `merge_datasets`, `filter_dataset`, `remap_dataset_classes`, `remove_images_and_labels`, `find_duplicate_images`, `yolo_to_coco_json`, `coco_json_to_yolo`, `load_data_yaml`, `save_data_yaml` |
| `orangecv.pipeline` | 14 composable OpenCV stages (`BUILTIN_STAGES`), `run_pipeline`, `generate_python_script` |
| `orangecv.detection` | `process_detections` post-processing utilities |
| `orangecv.training` | `yolo_schema` (`specs_for`, `build_effective_args`, `build_ultralytics_op_command`, YAML/JSON config I/O, `diff_yolo_configs`) |
| `orangecv.evaluation` | `evaluate_sequence`, `EvaluationConfig`, `EvaluationReport`, `cli` subprocess runner |
| `orangecv.models` *(optional)* | Lazy `ModelRegistry`, `YOLOAdapter`, `UltralyticsSAM3Backend` (`SegmentationBackend` protocol) |

### Verified Standalone Example

```python
import numpy as np
import orangecv as ocv

img = np.zeros((120, 160, 3), dtype=np.uint8)
blurred = ocv.gaussian_blur(img, ksize=5, sigma=1.0)
edges = ocv.canny_edges(blurred, low_threshold=50, high_threshold=150)

box = ocv.core.types.BBox(20, 20, 100, 90)
vis = ocv.draw_bbox(blurred, box, label="target", color=(0, 122, 255))
meta = ocv.get_image_metadata(vis)
print(meta.width, meta.height, meta.channels, edges.shape)
# Output: 160 120 3 (120, 160)
```

---

## 8. Architecture Overview

KushakshaAI separates headless computation (`orangecv`), shared application infrastructure (`kushaksha_ide.core`), and lazy-loaded Qt UI modules (`kushaksha_ide.modules`).

```mermaid
flowchart TB
    subgraph Core["kushaksha_ide.core (Zero Heavy DL Imports)"]
        Settings["AppSettings / ProjectManager<br/>(Workspace Context & Persistence)"]
        EnvSvc["EnvironmentService<br/>(Subprocess Probe & Cache)"]
        CapReg["CapabilityRegistry<br/>(Zero-Import Detection)"]
        Jobs["JobManager<br/>(QThreadPool + SubprocessRunner)"]
        HW["HardwareMonitorService<br/>(psutil + optional NVML)"]
    end

    subgraph Shell["kushaksha_ide.ui (PySide6 Shell)"]
        MainWin["MainWindow & Sidebar"]
        Host["Lazy ModuleHost & Capability Banners"]
    end

    subgraph Modules["Independent Lazy Modules"]
        Home["Home Dashboard"]
        Play["CV Playground"]
        Editor["Python IDE"]
        Annot["Annotation Studio"]
        DataUI["Dataset Manager"]
        Train["Training Studio"]
        Lab["Inference Lab + Video Preview"]
        EnvUI["Environment Manager"]
        HWUI["Hardware Monitor"]
    end

    subgraph Lib["orangecv (Standalone, Zero PySide6)"]
        OCVCore["core / features / stereo / media"]
        OCVData["annotation / datasets / pipeline"]
        OCVOpt["models / evaluation / training<br/>(Optional Extras & Subprocess CLI)"]
    end

    Settings --> MainWin
    EnvSvc -->|environment_changed| CapReg
    EnvSvc -->|environment_changed| MainWin
    CapReg --> Host
    MainWin --> Host
    Host --> Modules
    Jobs --> Modules
    HW --> HWUI
    Modules --> Lib
```

<details>
<summary>Repository Structure</summary>

```text
KushakshaAI/
├── ARCHITECTURE.md                  # Architecture decisions & interface contracts
├── CONTRIBUTING.md                  # Contributor setup & quality rules
├── DEPENDENCIES.md                  # Dependency separation & conflict notes
├── LICENSE                          # Official Apache License 2.0
├── NOTICE                           # Attribution & third-party license notices
├── TODO.md                          # Phase tracking
├── pyproject.toml                   # kushaksha-ide package & optional extras
├── docs/
│   ├── DATASET_MANAGER.md           # Dataset Manager & legacy fns.py comparison
│   ├── ENVIRONMENT_MANAGER.md       # EnvironmentService & live sync design
│   ├── INSTALLATION.md              # Detailed install & optional extras guide
│   ├── ROADMAP.md                   # Completed, in-progress, and planned work
│   ├── YOLO_CONFIG.md               # 8-group YOLO configuration system
│   └── assets/                      # Logo & real desktop screenshots
├── packages/orangecv/
│   ├── pyproject.toml               # Standalone orangecv package & extras
│   └── src/orangecv/                # core, features, stereo, media, annotation,
│                                    # datasets, detection, pipeline, models,
│                                    # evaluation, training
├── src/kushaksha_ide/
│   ├── app.py                       # kushaksha-ide entry point
│   ├── core/                        # settings, workspace, capabilities, env service,
│   │                                # jobs, hardware_monitor
│   ├── ui/                          # main_window, module_host, theme, command_palette
│   └── modules/                     # home, annotation, dataset_manager, playground,
│                                    # editor, training, inference_lab, sam_panel,
│                                    # hardware_monitor, env_manager, settings
└── tests/                           # pytest, pytest-qt, integration & isolation tests
```

</details>

---

## 9. Technology Stack

| Layer | Core (Always Installed) | Optional Extras (User-Controlled) |
| :--- | :--- | :--- |
| **Desktop UI** | `PySide6 >=6.7,<6.11`, `pyqtgraph >=0.13`, `Pygments >=2.17` | — |
| **Computer Vision** | `orangecv`, `numpy >=1.26,<3`, `opencv-python-headless >=4.10`, `Pillow >=10.0`, `PyYAML >=6.0` | — |
| **System & GPU Telemetry** | `psutil >=5.9` | `nvidia-ml-py >=12.0` (`[metrics]`) |
| **Deep Learning & Eval** | — | `torch >=2.4`, `torchvision >=0.19`, `ultralytics >=8.4.0`, `lap >=0.5` (`[yolo]`, `[sam]`), `easyocr >=1.7.0` (`[ocr]`), `pandas >=2.1` (`[eval]`) |
| **Development & QA** | — | `pytest >=8.0`, `pytest-qt >=4.4`, `ruff >=0.6`, `mypy >=1.11`, `types-PyYAML >=6.0` (`[dev]`) |

> **Why `opencv-python-headless`?** Mixing GUI `opencv-python` with `PySide6` on Linux X11 can trigger bundled Qt plugin (`libqxcb.so`) conflicts. KushakshaAI uses `opencv-python-headless` exclusively in the base environment.

---

## 10. Installation and Setup

Full details and troubleshooting notes are available in [docs/INSTALLATION.md](docs/INSTALLATION.md).

### Prerequisites
- **Python 3.11+** (tested on Python 3.12)
- [`uv`](https://docs.astral.sh/uv/) (recommended)

### Base Installation (Lightweight — Zero Deep Learning Dependencies)

```bash
git clone https://github.com/AltFallacy/KushAkshaAI.git
cd KushAkshaAI
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e packages/orangecv -e ".[dev,metrics]"
```

### Launch the Application

```bash
PYTHONPATH="" .venv/bin/kushaksha-ide
```

*(Clearing `PYTHONPATH=""` prevents host environments such as ROS Jazzy from injecting incompatible plugins; KushakshaAI also sanitizes `PYTHONPATH` automatically when launching managed subprocesses.)*

### Adding Optional ML Capabilities

You have two choices:
1. **Point Environment Manager at an existing PyTorch / Ultralytics venv (Recommended):** Keep KushakshaAI's `.venv` clean and let **Training Studio**, **Inference Lab**, and **Python IDE** run inside your existing ML environment.
2. **Install extras into `.venv` selectively:**
   ```bash
   uv pip install --python .venv/bin/python -e ".[yolo]"   # YOLO training / inference
   uv pip install --python .venv/bin/python -e ".[sam]"    # SAM 3 backend via Ultralytics
   uv pip install --python .venv/bin/python -e ".[ocr]"    # EasyOCR
   uv pip install --python .venv/bin/python -e ".[eval]"   # Evaluation DataFrame helpers
   ```

Model checkpoints (`.pt` weights) are **never** downloaded automatically—always supply local checkpoint paths.

---

## 11. Getting Started

### Your First 5-Minute Computer Vision Experiment (No GPU Needed)
1. Launch `PYTHONPATH="" .venv/bin/kushaksha-ide`.
2. Open **CV Playground** from the left sidebar.
3. Click **Synthetic Demo** (or **Open Image...** to load one of your own images).
4. Add stages such as `Grayscale`, `Gamma Correction`, or `Adaptive Threshold`, tweak their parameters, and inspect the original vs. processed result and per-stage timing.
5. Click **Export to Python IDE** to open the generated standalone OrangeCV script in the editor—ready to read, modify, and run.

### Exploring a Project or Running a Pretrained Model
1. From **Home**, click **New Workspace** or **Open Workspace**—then click **Open in Python IDE** to browse and edit project files.
2. To run YOLO training or inference, open **Environments**, select your PyTorch/Ultralytics interpreter, click **Use as Active Interpreter**, and optionally click **Verify Imports & CUDA**.
3. Open **Inference Lab**, choose an image, folder, or `.mp4` video and a local `.pt` model, click **Run Evaluation**, and watch the annotated predictions directly inside the **Video / Inference Preview** tab.

---

## 12. Screenshots and Demonstration

Real desktop captures from Ubuntu Linux (dark theme, default Orange/Obsidian palette):

### Home Dashboard & Workspaces
![Home Dashboard](docs/assets/screenshots/01-home-dashboard.png)

### Inference & Evaluation Laboratory (In-App Video Preview with Tracking)
![Inference Lab Video Preview](docs/assets/screenshots/10-inference-lab.png)

<details>
<summary><strong>View All Other Module Screenshots (8 More)</strong></summary>

#### CV Playground (Pure OpenCV/OrangeCV, Zero PyTorch)
![CV Playground](docs/assets/screenshots/03-cv-playground.png)

#### Annotation Studio
![Annotation Studio](docs/assets/screenshots/02-annotation-studio.png)

#### Dataset Manager (Health Audit — 41,567 Images / 250,115 Instances)
![Dataset Manager](docs/assets/screenshots/04-dataset-manager.png)

#### Python IDE (Workspace Explorer & Multi-Tab Editor)
![Python IDE](docs/assets/screenshots/05-python-ide.png)

#### Training Studio (Live Ultralytics Run & 8-Group Config)
![Training Studio](docs/assets/screenshots/06-training-studio.png)

#### Hardware Monitor (Live NVML Telemetry)
![Hardware Monitor](docs/assets/screenshots/07-hardware-monitor.png)

#### Environment Manager
![Environment Manager](docs/assets/screenshots/08-environments.png)

#### Settings
![Settings](docs/assets/screenshots/09-settings.png)

</details>

---

## 13. Current Implementation Status

### Implemented & Verified
- Modular PySide6 shell with lazy module loading, Dark/Light themes, Command Palette (`Ctrl+Shift+P`), and `JobManager` (`QThreadPool` + `QProcess`).
- Shared `ProjectManager` workspace context integrated across Home and the Python IDE (file explorer, multi-format tabs, dirty `*` prompts, workspace-rooted script execution).
- Authoritative `EnvironmentService` with live `CapabilityRegistry` propagation, conflict detection, and asynchronous runtime CUDA/import verification.
- Standalone `orangecv` library verified to import without `PySide6` or `torch`.
- CV Playground (14 pure OpenCV stages + Python code export).
- Annotation Studio (manual bbox/polygon tools, Class Manager, YOLO det/seg I/O, explicit save).
- Dataset Manager (creation, extended health audit, SHA-256 duplicates, paged preview, stratified/group split with cancellation, Copy/Move, merge, filter, remap, delete, YOLO ↔ COCO JSON).
- Training Studio (8-group YOLO config reconciled against installed Ultralytics `cfg/default.yaml`, custom script runner, live log plots).
- Inference Lab (external-venv CLI subprocess runner, image/folder/MP4 support, in-app **Video / Inference Preview** player, metrics, Failure Browser).
- Hardware Monitor (`psutil` CPU/RAM + optional NVML GPU telemetry).

### Partially Implemented / Pending Verification
- **Interactive canvas `W` SAM 3 prompting tool:** `UltralyticsSAM3Backend` and `SamPanelWidget` are implemented; interactive point/box canvas prompting is deferred pending local SAM 3 checkpoint verification.
- **Peak VRAM profiling:** Systematic 6 GB GPU memory benchmarking across YOLO, EasyOCR, and SAM 3 with local checkpoints is pending.

---

## 14. Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full breakdown. Planned future directions include:

- Language intelligence (Jedi/LSP autocomplete, go-to-definition, inline diagnostics) in the Python IDE.
- Integrated Python debugger with variable and image-array inspection.
- Git integration inside the workspace.
- Formal plugin/extension architecture for community CV nodes, annotation tools, and model backends.
- Experiment comparison dashboards and research-oriented workflows.
- Standalone packaging/installers for Linux, Windows, and macOS.

---

## 15. Testing and Development

Verified with `PYTHONPATH="" QT_QPA_PLATFORM=offscreen`:

| Check | Command | Verified Result |
| :--- | :--- | :--- |
| **Test Suite (`pytest` + `pytest-qt`)** | `PYTHONPATH="" QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q` | **75 passed** |
| **Formatting (`ruff format`)** | `PYTHONPATH="" .venv/bin/ruff format --check packages src tests` | **Passed** (`112 files already formatted`) |
| **Linting (`ruff check`)** | `PYTHONPATH="" .venv/bin/ruff check packages src tests` | **Passed** (`All checks passed!`) |
| **Type Checking (`mypy`)** | `PYTHONPATH="" .venv/bin/mypy packages/orangecv/src src` | **Passed** (`Success: no issues found in 98 source files`) |
| **OrangeCV Independence** | `PYTHONPATH="" .venv/bin/python -c "import orangecv, sys; assert 'PySide6' not in sys.modules; assert 'torch' not in sys.modules"` | **Passed** |

---

## 16. Contributing

Contributions from learners, engineers, and researchers are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, architectural boundaries (`orangecv` Qt-independence, zero-import startup probing, explicit save safety), and required checks before opening a pull request.

---

## 17. License and Acknowledgements

### License
KushakshaAI and OrangeCV are licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

External dependencies remain under their own original licenses (e.g., `PySide6` under LGPLv3 / GPLv3 / Commercial, `opencv-python-headless` under Apache-2.0, `NumPy` / `PyTorch` / `psutil` / `nvidia-ml-py` under BSD-3-Clause, and optional `Ultralytics` under AGPL-3.0 / Commercial). See [NOTICE](NOTICE) for full details.

### Acknowledgements
KushakshaAI builds upon the open-source Python ecosystem: **PySide6 (Qt for Python)**, **OpenCV**, **NumPy**, **PyQtGraph**, **psutil**, **PyYAML**, **Pillow**, **Pygments**, and optional integrations with **PyTorch**, **Ultralytics**, **EasyOCR**, and **NVIDIA Management Library (NVML)**. Mention of these projects does not imply endorsement by their respective maintainers.
