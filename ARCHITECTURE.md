# KushakshaAI — Proposed System Architecture

> **Status:** Phase 0 Complete — Updated Architecture & Revised Phase 1 Plan Pending Approval  
> **Target Repository:** `/home/sachinm/codingalright/KushakshaAI`  
> **Scope:** General-purpose Computer Vision IDE (NOT an extension of any specific YOLO project)  
> **Legacy Utility Source (Read-Only, Backed Up):** `/home/sachinm/codingalright/tridentwork/frame_vid_annotator/Annotation_Sofftware-main/gh_dist`  
> **Primary Stack:** Python 3.12 · PySide6 (`QGraphicsView`/`QGraphicsScene`) · `opencv-python-headless` · Standalone `OrangeCV` · Optional DL Extras (PyTorch, Ultralytics YOLO + SAM 3, EasyOCR)

---

## 1. Architectural Principles

> **Core Product Philosophy:** *Independent workflows, shared infrastructure, optional integrations, and user-controlled resource usage.*

1. **Independent Workflows (Scenarios A–H):**
   - Users must NOT be forced to install, initialize, load, or use YOLO, SAM 3, PyTorch, TensorRT, or NVML to access unrelated workflows:
     - **A.** Python IDE + OrangeCV only.
     - **B.** Annotation Studio strictly for manual annotation (no YOLO/SAM 3).
     - **C.** SAM 3 interactive segmentation without using/configuring YOLO.
     - **D.** YOLO auto-annotation without installing/using SAM 3.
     - **E.** Training Studio independently of Annotation Studio.
     - **F.** NVIDIA Hardware Monitoring Dashboard with no active training or inference.
     - **G.** CV Playground with conventional OpenCV/OrangeCV processing and no PyTorch.
     - **H.** Full CPU-supported functionality on machines without an NVIDIA GPU.
2. **Strict Headless Separation (`OrangeCV` has ZERO Qt/GUI or Mandatory DL Dependency):**
   - `orangecv` core depends only on NumPy, `opencv-python-headless`, `PyYAML`, and `Pillow` (`orangecv.core.types` is pure stdlib).
   - It never imports `PySide6`, `PyQt5`, `pygame`, or any display toolkit, and keeps PyTorch, Ultralytics, EasyOCR, and pandas strictly behind optional extras.
3. **Capability Registry & Zero-Import Lazy Loading:**
   - Optional dependencies are imported, initialized, and loaded **only** when their associated workflow is explicitly requested by the user.
   - A lightweight, extensible **`CapabilityRegistry`** tracks availability of `opencv`, `orangecv`, `pytorch`, `ultralytics`, `sam3`, `clip`, `easyocr`, `cuda`, `tensorrt`, `nvidia_monitoring`, etc.
   - Availability checks use **`importlib.util.find_spec()` / `importlib.metadata` / `shutil.which()`** — never importing heavy optional packages or creating CUDA contexts just to probe availability.
   - Missing dependencies/checkpoints show a clear explanation and installation/configuration action; **never silently download weights, install packages, or allocate GPU memory.**
4. **User-Controlled GPU Resource Management:**
   - KushakshaAI does **not** assume multiple DL workloads must run concurrently, and does **not** artificially block users who explicitly choose to run multiple workloads when hardware permits.
   - Detects NVIDIA hardware (optional `nvidia-ml-py`/NVML), monitors utilization/VRAM/temp/power/processes, warns clearly when free VRAM may be insufficient, avoids unnecessary allocations, and lets the owning workflow release model memory when no longer needed.
5. **Preserve Working Legacy Behavior Without Inheriting Legacy Assumptions:**
   - KushakshaAI is a **general-purpose CV IDE** — `gh_dist` is treated as a source of reusable utilities, never as the foundation of the new data model or UI.
   - `gh_dist` remains untouched and backed up in `legacy_backup/`.
6. **Taxonomy-Independent Annotation Engine & Explicit Saving:**
   - No hardcoded dataset class IDs, names, or `COCO_TO_PROJECT_MAP` values in the annotation engine.
   - Configurable **Class Manager** (custom IDs, names, colors, YOLO `data.yaml` import, per-project schemas, `TaxonomyMap` import/export profiles).
   - **Explicit saving by default** (`autosave_enabled=False`, `confirm_discard=True`, `write_batch_phase1_to_disk=False`).
7. **Non-Blocking UI & Subprocess Isolation:**
   - Inference, SAM 3 prompting, OCR, evaluation, and video export run on background workers (`QThreadPool`).
   - User Python scripts, PyTorch/Ultralytics training runs, and environment operations run in isolated subprocesses (`QProcess`) targeting the user-selected Python interpreter.

---

## 2. High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph CoreApp["Core Application (kushaksha_ide.core + ui)"]
        Shell["IDE Shell (MainWindow, Navigation, Theme, Command Palette)"]
        ProjMgr["Project / Workspace Manager"]
        Settings["Application Settings (QSettings + JSON/YAML)"]
        DepMgr["Dependency / Environment Manager"]
        CapReg["Capability Registry (Zero-Import Probes)"]
        ResMon["Resource Monitor (CPU/RAM + Optional NVML)"]
        Jobs["Async Job Runner (QThreadPool + QProcess)"]
    end

    subgraph Modules["Independent Workspace Modules (Lazy-Loaded)"]
        Editor["Python IDE"]
        AnnotUI["Annotation Studio (Manual + Opt. YOLO / SAM 3)"]
        TrainUI["Training Studio (PyTorch / Ultralytics + Metrics)"]
        LabUI["Inference Laboratory"]
        Playground["CV Playground (No PyTorch Required)"]
        DatasetUI["Dataset Manager (No DL Required)"]
        HwDash["Hardware Monitoring Dashboard (Standalone NVML)"]
    end

    subgraph OCV["orangecv (Standalone Headless Library — Zero Qt / Optional DL)"]
        Core["orangecv.core (types, config, geometry, image ops)"]
        Annot["orangecv.annotation (bbox/polygon, YOLO codec, merge, class map)"]
        Media["orangecv.media (image folder & video sources, writer)"]
        Data["orangecv.datasets (ops, validator, data.yaml)"]
        Pipe["orangecv.pipeline (OpenCV nodes, runner, codegen)"]
        Detect["orangecv.detection (filters, postprocess, TL color, opt. OCR)"]
        Eval["orangecv.evaluation (matching, metrics, temporal, export)"]
        Models["orangecv.models (opt. YOLO / SAM 3 adapters, unload)"]
        Train["orangecv.training (run config, callback/log metric parser)"]
    end

    subgraph Optional["Optional Runtimes & Hardware"]
        NVML["nvidia-ml-py / NVML (Optional)"]
        DL["PyTorch / Ultralytics / EasyOCR / SAM 3 (Optional Extras)"]
        PyEnvs["Managed Python Venvs / uv"]
    end

    Shell --> Editor & AnnotUI & TrainUI & LabUI & Playground & DatasetUI & HwDash
    CoreApp --> Modules
    HwDash --> ResMon
    ResMon -.optional.-> NVML
    TrainUI -.real training metrics.-> HwDash
    DepMgr --> PyEnvs
    CapReg --> DepMgr & ResMon

    AnnotUI --> Annot & Media
    AnnotUI -.optional.-> Detect & Models
    Playground --> Pipe & Core & Media
    DatasetUI --> Data & Annot
    LabUI --> Eval & Media
    LabUI -.optional.-> Models & Detect
    TrainUI --> Train
    TrainUI -.subprocess.-> PyEnvs
    Models -.lazy import.-> DL
```

### Independent Module Structure

```text
KushakshaAI
├── Core Application
│   ├── Project / Workspace Manager
│   ├── Application Settings
│   ├── Dependency Manager (venv / uv / extras)
│   ├── Resource Monitor (CPU/RAM + optional NVML)
│   └── Capability Registry (lightweight, zero-import probing)
├── OrangeCV (standalone, zero Qt, zero mandatory DL)
├── Annotation Studio
│   ├── Manual Annotation (default, zero DL required)
│   ├── YOLO Integration (Optional)
│   └── SAM 3 Integration (Optional, modular SegmentationBackend)
├── Training Studio (independent of Annotation Studio)
│   ├── PyTorch Integration
│   ├── Ultralytics Integration
│   ├── Training Configuration
│   ├── Experiment Tracking
│   └── Metrics & Visualisation
├── Inference Laboratory
├── Computer Vision Playground (zero PyTorch required)
├── Dataset Manager (zero DL required)
├── Python IDE
└── Hardware Monitoring Dashboard (standalone NVML + optional Training metrics)
```

---

## 3. Proposed Repository Layout

```text
KushakshaAI/
├── ARCHITECTURE.md
├── COMPONENT_INVENTORY.md
├── DEPENDENCIES.md
├── MIGRATION_PLAN.md
├── TODO.md
├── pyproject.toml                  # Workspace config (future Stage 6; defines extras)
├── packages/
│   └── orangecv/                   # Standalone headless library (ZERO PySide6 imports)
│       ├── pyproject.toml
│       └── src/orangecv/
│           ├── __init__.py
│           ├── core/
│           │   ├── types.py        # BBox, Polygon, Annotation, Detection, FrameMeta, ClassMap
│           │   ├── config.py       # ProjectConfig, ModelProfile, FilterConfig, RemapProfile
│           │   ├── geometry.py     # IoU, clipping, bbox↔norm YOLO, mask↔polygon, simplify
│           │   └── image_ops.py    # BGR/RGB/HSV conversions, resize/letterbox, filters
│           ├── media/
│           │   ├── sources.py      # ImageFolderSource, VideoSource, FrameSource protocol
│           │   └── writer.py       # Annotated video writer (mp4v/avc1 abstraction)
│           ├── annotation/
│           │   ├── yolo_codec.py   # Read/write YOLO det (5-col) & seg polygon (>5-col)
│           │   ├── merge.py        # IoU dedup merge (migrated from Main.py:427-432)
│           │   ├── class_map.py    # data.yaml loader (dict & list) + COCO→Project remap
│           │   └── session.py      # AnnotationStore, frame filter (class-based), dirty tracking
│           ├── detection/
│           │   ├── filters.py      # Migrated detection_core CONF_THRESHOLDS & is_valid_detection
│           │   ├── postprocess.py  # process_detections_core (decoupled from OCR/UI)
│           │   ├── traffic_light.py# Restored detect_traffic_light_color from git history
│           │   └── ocr.py          # Restored AsyncOCRProcessor + NullOCRProcessor + upscaling
│           ├── datasets/
│           │   ├── ops.py          # Migrated fns.py (safe splitext, ext filter, seed, stratify)
│           │   ├── validator.py    # Missing labels, corrupt images, OOB coords, class stats
│           │   └── yaml_io.py      # Safe data.yaml creation/editing/validation
│           ├── evaluation/
│           │   ├── matching.py     # Class-aware & class-agnostic IoU matching
│           │   ├── metrics.py      # P/R/F1, size buckets, per-class, mAP (new)
│           │   ├── temporal.py     # Fixed ObjectTracker (real track + FN continuity)
│           │   ├── failure_log.py  # FailureLogger (deduplicated frame snapshots)
│           │   ├── visualize.py    # draw_eval_frame overlay renderer
│           │   └── export.py       # JSON + CSV export (pandas optional, csv fallback)
│           ├── models/
│           │   ├── registry.py     # Lazy ModelRegistry, VRAM tracking, unload/evict
│           │   ├── yolo_adapter.py # Ultralytics predict/track wrapper (M1/M2/dual routing)
│           │   └── sam3_adapter.py # SAM 3 point/box/text/video wrapper + mask→polygon
│           ├── pipeline/
│           │   ├── nodes.py        # Pure OpenCV pipeline nodes (blur, Canny, HSV, CLAHE, etc.)
│           │   ├── runner.py       # DAG executor with per-node timing & caching
│           │   └── codegen.py      # Export playground graph to standalone Python script
│           └── training/
│               ├── config.py       # Training run spec (Ultralytics / generic PyTorch)
│               └── metrics_log.py  # CSV/JSON/stdout metric stream parser
│
└── src/kushaksha_ide/              # PySide6 Desktop IDE (consumes orangecv)
    ├── __init__.py
    ├── app.py                      # QApplication bootstrap, HiDPI, theme, crash handler
    ├── core/
    │   ├── workspace.py            # Project/workspace model, recent projects, persistence
    │   ├── settings.py             # QSettings + typed settings (theme, keybinds, autosave, env)
    │   ├── capabilities.py         # Zero-import CapabilityRegistry (packages, CUDA, NVML, CLI)
    │   ├── hardware_monitor.py     # CPU/RAM (psutil) + optional NVML snapshot provider & sampler
    │   ├── commands.py             # Command registry & Command Palette
    │   └── jobs.py                 # QThreadPool task runner + QProcess subprocess runner
    ├── ui/
    │   ├── main_window.py          # Dockable IDE shell, sidebar nav, status bar
    │   ├── theme.py                # Dark/light QSS design tokens & icon helper
    │   ├── module_host.py          # Lazy module loader (instantiates panels only on first open)
    │   └── widgets/                # Shared status pills, log console, empty/missing-dep cards
    ├── modules/
    │   ├── home/                   # Welcome / project picker / capability status overview
    │   ├── hardware_monitor/       # Standalone NVIDIA + system Monitoring Dashboard
    │   ├── editor/                 # Python IDE, syntax highlight, run in selected env
    │   ├── annotation/
    │   │   ├── studio_widget.py    # Annotation Studio container (manual works w/ zero DL)
    │   │   ├── canvas_view.py      # QGraphicsView (zoom, pan, crosshair, fit-to-view)
    │   │   ├── canvas_scene.py     # QGraphicsScene (image pixmap, bbox/polygon items)
    │   │   ├── items.py            # BBoxItem, PolygonItem, VertexHandleItem
    │   │   ├── tools.py            # Select/Edit, BBoxDraw, PolygonDraw, opt. SAM3Prompt
    │   │   ├── undo_commands.py    # QUndoStack commands
    │   │   └── timeline_bar.py     # Frame/video scrubber + jump/filter/playback controls
    │   ├── sam_panel/              # Optional SAM 3 prompt UI (lazy; shows config if missing)
    │   ├── playground/             # CV Playground (OpenCV/OrangeCV; no PyTorch required)
    │   ├── training/               # Training Studio (independent; publishes real metrics stream)
    │   ├── dataset_manager/        # Dataset Manager (no DL required)
    │   ├── env_manager/            # Dependency / Environment Manager (venv/uv/conflicts)
    │   └── inference_lab/          # Inference Laboratory & evaluation browser
    └── tests/                      # pytest + pytest-qt integration tests (headless offscreen)
```

---

## 4. Detailed Subsystem Design

### 4.1 PySide6 Desktop IDE Shell (`kushaksha_ide.ui`)
- `QMainWindow` with dockable panels (`QDockWidget` or Qt Advanced Docking System later if needed) and **Workspace Perspectives**: *Annotate*, *Code*, *Playground*, *Dataset*, *Train*, *Inference Lab*.
- Global status bar showing active project, selected Python interpreter, GPU/VRAM usage (polled safely via `torch`/`nvidia-smi` when enabled), background job progress, and autosave indicator.
- Unified **Command Palette** (`Ctrl+Shift+P`) and configurable keyboard shortcuts so migrated legacy shortcuts work out of the box without collisions.

### 4.2 Python Code Editor (`modules/editor`)
- Multi-tab editor backed by `QPlainTextEdit` with custom line-number gutter, code folding, and syntax highlighting (avoids heavy `QScintilla` C++ wheel issues unless added later), or optional `QScintilla`/`pygments` enhancer.
- Runs scripts via `QProcess` using the interpreter selected in **Environment Manager**, streaming stdout/stderr to the integrated console.
- Quick actions: *Run Current File*, *Open in CV Playground*, *Send Image Output to Annotation Studio*.

### 4.3 OrangeCV Library (`packages/orangecv`)
- **Zero Qt dependency invariant**, enforced by a CI/pytest import-guard test (`assert "PySide6" not in sys.modules`).
- Typed dataclasses (`BBox`, `Polygon`, `AnnotationRecord`, `FrameAnnotations`, `Detection`, `ClassMap`, `EvaluationReport`).
- Clean public API (`orangecv.__init__` and submodules) suitable for standalone CLI scripts, notebooks, or `pytest` without a display server.
- Optional dependency extras (`[vision]`, `[yolo]`, `[ocr]`, `[sam]`, `[eval]`, `[torch]`) so lightweight environments stay fast.

### 4.4 Annotation Studio (`modules/annotation`)
- **Taxonomy-Independent:** Consumes the active project's `ClassSchema` (custom IDs, editable names, individual colors, import/export via `TaxonomyMap`).
- **Canvas:** `QGraphicsView` + `QGraphicsScene` rendering the image as a `QGraphicsPixmapItem` at native pixel coordinates `(0..W, 0..H)`.
  - Qt transforms (`fitInView`, `scale`, `translate`, `mapToScene`) handle **aspect-ratio-preserving zoom/pan** natively — completely eliminating Pygame's stretching distortion and legacy `SCALE_CORR_X/Y` / `OFFSET_X/Y` hacks.
  - Mouse events convert directly to **image-space floats**, clamped cleanly to `[0, W] × [0, H]`.
- **Two-Phase Workflow Preserved:**
  - **Phase 1 (Batch Auto-Annotate):** Runs in a background worker (`QThreadPool`), streams progress bar updates and optional live preview, supports cancel/skip-to-review at any frame. **Does NOT write to disk unless user explicitly enables Phase 1 write.**
  - **Phase 2 (Interactive Review):** Frame-by-frame or video scrubber review distinguishing annotation source badges (existing, manual, model, SAM 3) and individual per-class colors.
- **Undo/Redo:** `QUndoStack` replaces `manual_boxes.pop()`. Supports undoing add, delete, erase-all, vertex edit, move/resize, relabel, and auto-annotation merge!
- **Explicit Save Semantics (Approved Default):** Dirty-flag tracking per frame with **Save**, **Save All**, unsaved-change indicators (`*`), and confirmation dialog before closing/discarding. Optional **Autosave** toggle in settings (OFF by default).

### 4.5 SAM 3 Integration (`orangecv.models.sam3_adapter` + `modules/sam_panel`)
- **Verified Details:** See [docs/SAM3_VERIFICATION.md](file:///home/sachinm/codingalright/KushakshaAI/docs/SAM3_VERIFICATION.md).
- **Modular Backend Protocol:** Built behind `orangecv.core.types.SegmentationBackend` so future backends (SAM 2, FastSAM, ONNX, official Meta `sam3`) swap in without touching Annotation Studio UI code.
- **Initial Implementation (`UltralyticsSAM3Backend`):**
  - Interactive point/box prompts via `SAM3Predictor` (`build_interactive_sam3` — no `clip` needed).
  - Text/semantic prompts via `SAM3SemanticPredictor` (guarded check for optional `clip` dependency — blocks silent `pip install`).
  - Video propagation via `SAM3VideoPredictor` (`clear_non_cond_mem=True`).
  - **Never auto-downloads checkpoints** — asserts local `.pt`/`.pth` file exists before loading (`"sam3"` required in filename stem).
- Converts returned binary masks into simplified normalized polygons (`cv2.findContours` + `cv2.approxPolyDP`) or tight bounding boxes.
- **6 GB VRAM Policy:** All inference runs off the UI thread. `ModelRegistry` checks VRAM, unloads competing models, uses `fp16` where supported, and catches OOM with CPU fallback recovery.

### 4.6 YOLO Annotation Support (`orangecv.annotation` + `orangecv.models.yolo_adapter`)
- **Formats:**
  - Detection: `<class_id> <xc> <yc> <w> <h>` (full parity with `Main.py`).
  - Segmentation: `<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>` (new — fixes `ValueError` in legacy loader).
  - Read-only tolerance for float class IDs (preserving `fns.py:contains_class` behavior) and atomic writes (temp file + `os.replace`).
- **Dual-Model Routing Preserved:** M1 (custom), M2 (base COCO), or Dual (M1 for `CUSTOM_CLASSES`, M2 for rest) via editable `RemapProfile` configs.
- **Merge & Dedup Preserved:** `merge_annotations(existing, incoming, iou_thresh)` using `orangecv.core.geometry.compute_iou`.

### 4.7 Manual Annotation Tools (`modules/annotation/tools.py`)
- Tool state machine inside the `QGraphicsView`:
  - **Select / Edit (`V`):** Click to select, drag interior to move, drag 8 corner/edge handles to resize, drag polygon vertices, change class via dropdown or `0–9` / `C`.
  - **Bounding Box (`R` / default draw mode):** Click-drag rubber-band draw with live crosshair overlay.
  - **Polygon (`P`):** Click to add vertices, snap/double-click/`Enter` to close, `Backspace` to pop last vertex, `Esc` to cancel. Right-click vertex to remove, Shift-click edge to insert.
  - **SAM 3 Prompt (`W`):** Left-click positive point, right-click negative point, drag prompt box, or run text prompt.
  - **Delete:** Right-click box (legacy muscle memory, configurable) or `Delete`/`Backspace` on selection.

### 4.8 Computer Vision Playground (`orangecv.pipeline` + `modules/playground`)
- Visual ordered pipeline (stage list or node canvas) wrapping pure `orangecv.pipeline` operations: resize, color space (RGB/HSV/LAB/Gray), CLAHE, Gaussian/Median/Bilateral blur, Canny/Sobel, morphology, threshold/adaptive threshold, contour detection, HSV color mask (reusing traffic light HSV logic).
- Live side-by-side or wipe comparison between original and processed frame (with parameter sliders and per-stage execution time in ms).
- One-click **Export to Python** generating clean standalone script using `orangecv` / `cv2`, runnable directly in the Code Editor.

### 4.9 PyTorch Training Dashboard (`orangecv.training` + `modules/training`)
- Supports launching Ultralytics YOLO training (`yolo train` / Python wrapper) and custom PyTorch training scripts from the Code Editor.
- Runs as a managed `QProcess` in the chosen Python environment (keeps IDE responsive and avoids leaking CUDA memory inside the IDE process!).
- Parses `results.csv` / JSONL / stdout metrics into live plots (train/val loss, mAP50, mAP50-95, precision, recall, learning rate).
- Controls: Start, Graceful Stop, Hyperparameter YAML editor, Checkpoint browser (with one-click *Send to Inference Lab* or *Use as Auto-Annotator Model*).

### 4.10 Dataset Manager (`orangecv.datasets` + `modules/dataset_manager`)
- Migrates and hardens all 5 functions from `fns.py` (`move_images_and_labels`, `copy_images_and_labels`, `contains_class`, `conditional_sample_copy`, `reorganize_dataset_split`).
- Adds:
  - Extension-aware image scanning and safe `os.path.splitext` pairing (fixes multi-dot filename bug).
  - Dataset Health Audit: orphaned images/labels, corrupt files, out-of-bounds boxes, empty labels, malformed polygon/bbox lines.
  - Class distribution bar charts, bbox area histograms (reusing `SMALL_THRESH`/`MEDIUM_THRESH`).
  - Reproducible train/val/test split (configurable folder naming `val` vs `valid`, RNG seed, optional class stratification).
  - Visual `data.yaml` editor (canonical list/dict serialization).

### 4.11 Python Environment Manager (`modules/env_manager`)
- Auto-discovers system Python, project `.venv`/`venv`, and `tridentwork/.venv` style environments (plus `uv` executable verified at `/home/sachinm/.local/bin/uv` v0.12.7).
- Read-only diagnostic inspector checking: Python version, CUDA/PyTorch availability, `PySide6` vs `PyQt5` conflict, duplicate OpenCV wheels (`opencv-python` vs `-contrib` vs `-headless`), NumPy major version, `ultralytics`, `easyocr`, `sam3`.
- Create new isolated environments via `uv venv`, install curated extras after explicit user confirmation, and assign interpreter per IDE project.

### 4.12 Model Inference Laboratory (`orangecv.evaluation` + `modules/inference_lab`)
- Unifies legacy `practice.py` (video playback + tracking + OCR + video export) and `eval_pipeline.py` (GT evaluation + temporal metrics + failure logging) into one interactive UI.
- Modes: Single Image, Image Folder, Video File (with play/pause/scrub + optional `mp4v` export), Side-by-Side Model Comparison (e.g., M1 vs M2 or checkpoint A vs B).
- Displays overall, per-class, and per-size (small/medium/large) P/R/F1 tables, temporal stability table (consistency, flicker, jitter, persistence streak), and clickable **Failure Browser** that opens flagged frames directly in Annotation Studio for correction!

### 4.13 Capability Registry (`kushaksha_ide.core.capabilities`)
- Lightweight, extensible dataclass registry (NOT a heavyweight plugin engine).
- Each entry (`CapabilityStatus`): `key`, `available: bool`, `version: str | None`, `provider: str`, `reason: str | None`, `install_hint: str | None`, `extra_group: str | None`.
- Default probed capabilities (via **zero-import** `importlib.util.find_spec` / `importlib.metadata` / `shutil.which` — never importing `torch`, `ultralytics`, `easyocr`, or creating CUDA contexts):
  - `opencv` (`cv2` / `opencv-python-headless`)
  - `orangecv` (`orangecv`)
  - `pytorch` (`torch`)
  - `ultralytics` (`ultralytics`)
  - `sam3` (requires `ultralytics` SAM 3 module spec or future standalone backend + note that checkpoint is user-supplied)
  - `clip` (optional for SAM 3 text/semantic prompting)
  - `easyocr` (`easyocr`)
  - `cuda` (detected via NVML / `nvidia-smi` presence — zero GPU allocation on startup)
  - `tensorrt` (`tensorrt`)
  - `nvidia_monitoring` (`pynvml` / `nvidia-ml-py`)
- Modules query `registry.get("sam3")` or `registry.require("ultralytics")`; when unavailable, the UI displays a clear missing-dependency/configuration card with the exact `uv pip install -e ".[extra]"` hint instead of crashing or silently installing anything.
- Supports `register_probe(key, probe_fn)` so future third-party integrations can register capabilities cleanly.

### 4.14 Hardware Monitoring Dashboard & Resource Policy (`core.hardware_monitor` + `modules/hardware_monitor`)
- **Standalone Utility:** Fully usable even when no training, inference, or annotation session is active.
- **Optional Dependency:** Uses `nvidia-ml-py` (`pynvml`) when installed; degrades gracefully on non-NVIDIA systems or when `nvidia-ml-py` is missing (still showing CPU/RAM via `psutil` + a clear install hint for NVML).
- **Hardware Telemetry (from real NVML queries):**
  - GPU name, architecture (where supported by driver/NVML), driver version.
  - Total / used / free VRAM, GPU core utilization %, memory controller utilization %.
  - Temperature (°C), power draw (W) and power limit (W) where supported.
  - Active GPU processes (PID, name/cmdline via `psutil`, per-process VRAM where supported).
- **Optional Training Studio Metric Feed (strictly decoupled):**
  - Separate `TrainingMetricsSnapshot` dataclass pushed **only** by an active Training Studio run (parsed from real framework callbacks / `results.csv` / JSONL): current/total epoch, batch progress, train/val loss, precision, recall, mAP, LR, elapsed duration, ETA.
  - **Never fabricated or inferred from NVML.**
- **User-Controlled GPU Policy:**
  - Warns when free VRAM is likely insufficient for a requested model/task.
  - Lets workflows release/unload models explicitly when done.
  - Never artificially blocks users who intentionally run concurrent GPU workloads when hardware permits.

---

## 5. Module Interface Contracts

| Producer → Consumer | Contract / Data Type | Notes |
|---|---|---|
| `orangecv.core.types` → All | `BBox`, `Polygon`, `AnnotationRecord`, `FrameAnnotations`, `ClassDefinition`, `ClassSchema`, `TaxonomyMap`, `SavePolicy`, `Detection`, `SegmentationPrompt`, `SegmentationMask`, `SegmentationBackend` | Pure stdlib dataclasses/protocols; JSON-safe (locked in Phase 0) |
| `kushaksha_ide.core.capabilities` → All UI modules | `CapabilityStatus`, `CapabilityRegistry.get(key)`, `is_available(key)`, `all_statuses()`, `register_probe(key, fn)` | Zero-import probes; no silent installs/downloads |
| `kushaksha_ide.core.hardware_monitor` → Hardware Dashboard / Status Bar / Training | `SystemSnapshot`, `GpuSnapshot`, `GpuProcessInfo`, `HardwareMonitorService` | Optional `pynvml`; works w/o NVIDIA GPU; CPU/RAM via `psutil` |
| `kushaksha_ide.core.workspace` → All UI modules | `ProjectWorkspace`, `ProjectManager` (open/create/recent/save metadata) | Independent of dataset taxonomy & DL backends |
| `kushaksha_ide.core.settings` → All UI modules | `AppSettings` (theme, save policy, interpreter, keymap, polling interval) | Persisted cleanly; explicit save default |
| `orangecv.media.sources` → Studio / Lab / Playground | `FrameSource` protocol: `__len__()`, `get_frame(index) -> np.ndarray`, `get_meta(index) -> FrameMeta`, `close()` | Unifies `ImageFolderSource` and `VideoSource` with bounded LRU cache |
| `orangecv.annotation.yolo_codec` ↔ Studio / Dataset | `load_yolo_labels(path, img_w, img_h) -> list[AnnotationRecord]` · `save_yolo_labels(path, records, img_w, img_h, atomic=True)` | Supports 5-col bbox & `>5`-col polygon; float class IDs |
| `orangecv.detection.postprocess` → Studio / Lab | `process_detections(...) -> list[Detection]` | Optional `ocr_service=None`, taxonomy-independent |
| `orangecv.models.registry` → Opt. Studio / Lab / SAM Panel | `ModelRegistry.acquire(profile)`, `release(key)`, `active_models()` | Lazy loading & workflow-controlled release; advisory VRAM warnings |
| `orangecv.evaluation` → Inference Lab | `evaluate_sequence(...) -> EvaluationReport` | Headless; emits progress callback for `QThreadPool` |
| `orangecv.training` → Training Studio → Hardware Dashboard | `TrainingMetricsSnapshot` | Real framework callbacks/logs only; never fabricated from NVML |
| `kushaksha_ide.core.jobs` → All UI modules | `JobHandle(cancel, finished, failed, progress)` | Standard signal/slot wrapper for background threads & `QProcess` |

---

## 6. Agent Organization & Module Ownership (Stage 5)

As **Primary Technical Lead**, I own the architecture, interface contracts, integration reviews, and shared root configs. Parallel work will only proceed with **strictly disjoint file ownership** — no two agents may edit the same file independently.

| Role | Owned Paths (Exclusive Write Scope) | Primary Responsibilities | Must NOT Touch |
|---|---|---|---|
| **Technical Lead (Primary)** | `pyproject.toml`, `*.md`, `packages/orangecv/src/orangecv/core/types.py`, `src/kushaksha_ide/app.py`, integration merges | Interface contracts, PR/diff reviews, test gates, dependency pinning, cross-module wiring | Does not bypass review gates |
| **OrangeCV Library Agent** | `packages/orangecv/src/orangecv/{core,media,detection,datasets,pipeline}/` (except `core/types.py`) | Port `detection_core.py`, `fns.py`, restore OCR & traffic light color, `pipeline` nodes/codegen, dataset validator, zero-Qt import guard | `src/kushaksha_ide/**` |
| **Annotation Migration Agent** | `packages/orangecv/src/orangecv/annotation/`, `src/kushaksha_ide/modules/annotation/` | YOLO det/seg codec, `merge`, `class_map`, `QGraphicsView`/`QGraphicsScene` canvas, bbox/polygon items & tools, `QUndoStack`, timeline, two-phase workflow | `orangecv/models/**`, `orangecv/evaluation/**`, other IDE modules |
| **Deep Learning Integration Agent** | `packages/orangecv/src/orangecv/{models,evaluation,training}/`, `src/kushaksha_ide/modules/{sam_panel,training,inference_lab}/` | `ModelRegistry` (6 GB VRAM guard), YOLO adapter, SAM 3 adapter, fixed `eval_pipeline` (`ObjectTracker`, class-aware matching), training runner/dashboard | `modules/annotation/canvas*`, `orangecv/annotation/**` |
| **UI Architecture Agent** | `src/kushaksha_ide/{core,ui}/`, `src/kushaksha_ide/modules/{editor,playground,dataset_manager,env_manager}/` | Main window shell, docks, theme, command palette, `QThreadPool`/`QProcess` runner, Code Editor, Playground UI, Dataset UI, Env Manager UI | `packages/orangecv/**`, `modules/annotation/items.py` |
| **Testing & Docs Agent** | `tests/`, `packages/orangecv/tests/`, `docs/` (excluding root contracts during design) | Unit tests (codecs, IoU, filters, tracker, `fns`), offscreen `pytest-qt` canvas tests, zero-Qt import test, parity fixtures, user docs | Production source files unless explicitly assigned a bugfix packet |

### Delegation Sequencing Rules
1. **Contract-first lock:** `orangecv.core.types` and `pyproject.toml` are finalized before spawning parallel agents.
2. **Parallelizable waves:**
   - *Wave A (Headless foundation):* OrangeCV Core/Datasets/Detection + Annotation Codec + DL Evaluation/Models can proceed in parallel once `core/types.py` is locked.
   - *Wave B (IDE shell + widgets):* UI Shell (`main_window`, `jobs`) first, then Annotation Studio, Playground UI, Dataset UI, Env Manager, Code Editor, and Inference Lab/SAM Panel in parallel.
   - *Wave C (Verification):* Testing Agent runs parity checks, offscreen Qt smoke tests, and VRAM profiling on the integrated tree.

---

## 7. Phase 8 Stabilisation Updates
- **Central Environment Synchronisation:** `kushaksha_ide.core.environment_service.EnvironmentService` is the single authoritative source of truth for the active Python interpreter. All modules (`CapabilityRegistry`, `MainWindow`, `HomeWidget`, `SettingsWidget`, `EnvironmentWidget`, `TrainingStudioWidget`, `InferenceLabWidget`, `SamPanelWidget`, `AnnotationStudioWidget`) subscribe to `environment_changed` and query the selected interpreter via subprocess probes (`PYTHONPATH=""`) rather than reading the IDE's own `.venv`. See `docs/ENVIRONMENT_MANAGER.md`.
- **YOLO Configuration System:** `orangecv.training.yolo_schema` + `YoloConfigWidget` provide 8 expandable parameter groups covering `train`/`val`/`predict`/`export` and `detect`/`segment`/`pose`/`obb`/`classify`, reconciled dynamically against the selected environment's Ultralytics `cfg/default.yaml`. See `docs/YOLO_CONFIG.md`.
- **Dataset Manager Completeness:** `orangecv.datasets` + `DatasetManagerWidget` expose creation, extended validation, SHA-256 duplicate scanning, paged lazy annotation preview, stratified/group-aware splitting, explicit copy/move, merge, filter, class remap/removal, stem deletion, and YOLO <-> COCO JSON conversion. See `docs/DATASET_MANAGER.md`.
