# KushakshaAI Roadmap

This roadmap reflects the actual implementation state of KushakshaAI across completed engineering phases and planned future work.

## Completed (Phases 0–8 Core)

- **Application Shell & Core Infrastructure**: Typed `AppSettings`, workspace management, `JobManager` (`QThreadPool` + `SubprocessRunner` with ROS `PYTHONPATH` sanitization), dark/light Orange-Obsidian theme, command palette foundation.
- **Environment Sync & Capability Registry**: Authoritative `EnvironmentService` probing target interpreters via subprocess without importing heavyweight ML libraries into the IDE process; live `CapabilityRegistry` refresh across all modules.
- **Hardware Monitoring**: Real-time CPU, RAM, and optional NVML NVIDIA GPU metrics (VRAM, utilisation, temperature, power, active GPU processes) with CPU-only fallback.
- **OrangeCV (`orangecv`)**: Standalone, PySide6-free CV library covering Image I/O, image processing, color operations, drawing, geometry, feature extraction, stereo vision, annotation codecs, dataset operations, detection post-processing, pipeline nodes/codegen, evaluation, and training schemas.
- **Annotation Studio**: `QGraphicsView`/`QGraphicsScene` canvas, bounding-box and polygon tools, `QUndoStack` undo/redo, taxonomy-independent Class Manager, YOLO det/seg load/save, explicit save/unsaved tracking + optional autosave, optional YOLO/SAM 3 assist panels.
- **Dataset Manager**: Dataset structure creation, extended health validation, SHA-256 duplicate scanning, paged lazy annotation preview, stratified/group-aware splitting with cancellation, explicit Copy/Move pairs, merge, filter, class remap/removal, stem deletion, and YOLO ↔ COCO JSON conversion.
- **Training Studio**: Complete `YoloConfigWidget` (8 groups, `train`/`val`/`predict`/`export`, task-specific visibility, version reconciliation against installed Ultralytics `cfg/default.yaml`, Save/Load/Duplicate/Compare/Inspect Effective Args) + custom script runner and live loss/mAP plots.
- **Inference Laboratory & Evaluation**: Class-aware evaluation pipeline (`ObjectTracker`, P/R/F1, temporal metrics, failure logging, `mp4v` export, clickable Failure Browser linking into Annotation Studio).
- **Python IDE & CV Playground**: Multi-tab Python editor with syntax highlighting and selected-venv execution; 14-stage pure OpenCV/OrangeCV visual pipeline builder with per-stage timing and standalone Python script export.

---

## In Progress / Pending Verification

- **Interactive Desktop & Visual Acceptance**: Live X11/Wayland visual review of Dark and Light themes, HiDPI scaling, and manual screenshot capture ([docs/assets/screenshots/README.md](assets/screenshots/README.md)).
- **Interactive Canvas SAM 3 Tool (`W` shortcut)**: Wiring live point/box prompting on the `QGraphicsView` canvas to emit `QUndoStack`-backed `PolygonItem`/`BBoxItem` entries (pending local SAM 3 checkpoint verification).
- **GPU VRAM Profiling**: Measuring and documenting peak VRAM budgets (target 6 GB GPU) across YOLO, EasyOCR, and SAM 3 with local checkpoints.

---

## Planned Future Possibilities

- **Language Intelligence**: Jedi / LSP-backed autocomplete, go-to-definition, and inline diagnostics in the Python IDE.
- **Integrated Python Debugger**: Breakpoints, variable/image-array inspection, and step debugging.
- **Git Integration**: Repository status, diff view, branch management, and dataset/experiment versioning awareness.
- **Extension Architecture & Marketplace**: Formal public extension API for third-party CV nodes, annotation tools, and model adapters.
- **Research-Oriented CV Workflows**: Experiment comparison dashboards, ablation tables, and reproducible paper-ready pipeline exports.
- **Packaging & Distribution**: Standalone installers / wheels for Linux, Windows, and macOS.
