# KushakshaAI — Implementation Roadmap & TODO

> **Gate:** Do **not** begin Phase 0 or any code changes until the user approves [ARCHITECTURE.md](file:///home/sachinm/codingalright/KushakshaAI/ARCHITECTURE.md) and [MIGRATION_PLAN.md](file:///home/sachinm/codingalright/KushakshaAI/MIGRATION_PLAN.md).  
> **Rule:** Never touch legacy `gh_dist`. Run `pytest` after every significant change. Never replace working logic with mocks or placeholders.

**Owner Role Key:**
- `[Lead]` Primary Technical Lead
- `[OCV]` OrangeCV Library Agent
- `[Annot]` Annotation Migration Agent
- `[DL]` Deep Learning Integration Agent
- `[UI]` UI Architecture Agent
- `[QA]` Testing & Docs Agent

---

## Phase 0 — Approval, Baseline & Environment Foundation
- [x] `[Lead]` Obtain user approval on architecture, taxonomy independence, explicit save default, and SAM 3 modular backend
- [x] `[Lead]` Verify Ultralytics 8.4.48 SAM 3 API, prompting modes, checkpoint rules, `clip` caveat, and memory profile → [docs/SAM3_VERIFICATION.md](file:///home/sachinm/codingalright/KushakshaAI/docs/SAM3_VERIFICATION.md)
- [x] `[Lead]` Create complete backup snapshot of `gh_dist` (tarball + SHA256 + staged/unstaged patches + untracked list) in gitignored `legacy_backup/`
- [x] `[Lead]` Create `KushakshaAI` `pyproject.toml`, `.editorconfig` (LF), `.gitignore`, and `packages/orangecv/pyproject.toml` (DL deps separated into optional extras)
- [x] `[Lead]` Create isolated `uv` venv at `.venv` (`PySide6`, `opencv-python-headless`, `orangecv` editable, `kushaksha-ide` editable, `pytest`, `pytest-qt`, `ruff`, `mypy`) — no `pygame`, no `PyQt5`, no GUI OpenCV
- [x] `[Lead]` Lock taxonomy-independent `packages/orangecv/src/orangecv/core/types.py` interface contracts (`ClassDefinition`, `ClassSchema`, `TaxonomyMap`, `BBox`, `Polygon`, `AnnotationRecord`, `FrameAnnotations`, `SegmentationBackend`, `SavePolicy`)
- [x] `[QA]` Smoke test: `PySide6` offscreen + `cv2` headless + zero-Qt import guard + core type unit tests pass via `pytest`

## Phase 1 — Core Application Shell & Foundations *(Complete)*
> Priorities: independent workflow shell, navigation, theme, project/workspace management, settings, capability registry, and hardware monitoring foundations. **Zero DL imports at startup; no premature integration implementations.**

- [x] `[UI]` Implement `src/kushaksha_ide/core/settings.py` (typed `AppSettings`: theme, `SavePolicy` defaulting to explicit save, active Python interpreter, hardware polling interval, recent workspaces)
- [x] `[UI]` Implement `src/kushaksha_ide/core/workspace.py` (`ProjectWorkspace` & `ProjectManager`: create/open/save/recent, independent of dataset taxonomy or DL backends)
- [x] `[UI]` Implement `src/kushaksha_ide/core/capabilities.py` (lightweight, extensible zero-import `CapabilityRegistry` using `importlib.util.find_spec`, `importlib.metadata`, `shutil.which`; probes `opencv`, `orangecv`, `pytorch`, `ultralytics`, `sam3`, `clip`, `easyocr`, `cuda`, `tensorrt`, `nvidia_monitoring`)
- [x] `[UI]` Implement `src/kushaksha_ide/core/hardware_monitor.py` (`SystemSnapshot`, `GpuSnapshot`, `GpuProcessInfo`, `HardwareMonitorService` using `psutil` + optional `nvidia-ml-py`/NVML; graceful fallback when NVML or NVIDIA GPU absent; zero fabricated training metrics)
- [x] `[UI]` Implement `src/kushaksha_ide/core/jobs.py` (`QThreadPool` + `QProcess` async runner with progress/cancel/error signals, stripping foreign `PYTHONPATH` like ROS Jazzy)
- [x] `[UI]` Implement `src/kushaksha_ide/ui/theme.py` (dark/light QSS design tokens & clean spacing/typography)
- [x] `[UI]` Implement `src/kushaksha_ide/ui/module_host.py` (lazy module loader that instantiates workspace modules only when first opened) + shared missing-dependency/configuration card widget
- [x] `[UI]` Implement `src/kushaksha_ide/ui/main_window.py` (sidebar navigation covering all independent modules, dockable shell, status bar with active project/env/capability summary/CPU-RAM-VRAM pill, Command Palette)
- [x] `[UI]` Implement `src/kushaksha_ide/modules/home/` (welcome screen, recent projects, live Capability Registry status table)
- [x] `[UI]` Implement `src/kushaksha_ide/modules/hardware_monitor/` (standalone Hardware Monitoring Dashboard: CPU/RAM + optional NVML GPU stats, processes, and reserved real-metric slot for future Training Studio integration)
- [x] `[UI]` Implement `src/kushaksha_ide/app.py` (`QApplication` bootstrap, HiDPI, theme, clean CLI entry point)
- [x] `[QA]` Tests: zero-import startup guard (no `torch`/`ultralytics`/`easyocr`/`pynvml` loaded on shell init), `CapabilityRegistry` unit tests (available/missing/custom probe), `HardwareMonitorService` fallback tests (no NVML / no GPU), `ProjectManager` & `AppSettings` round-trip tests, offscreen `pytest-qt` shell & navigation smoke tests

## Phase 2 — `orangecv` Headless Core & Legacy Utility Ports *(Complete)*
- [x] `[OCV]` Implement `core/config.py`, `core/io.py`, `core/color.py`, `core/geometry.py` (`compute_iou`, clipping, bbox↔YOLO norm, mask↔polygon, camera intrinsics/extrinsics), `core/image_ops.py`, `core/drawing.py`
- [x] `[OCV]` Implement `features/` (contours, keypoints, descriptors, BFMatcher ratio test) and `stereo/` (calibration, rectification, SGBM disparity, depth, point cloud reprojection)
- [x] `[OCV]` Implement `media/sources.py` (`FrameSource`, `ImageFolderSource`, `VideoSource`, LRU cache), `media/timecode.py` (`parse_time_to_seconds`, `format_timestamp`), `media/writer.py`
- [x] `[OCV]` Port `detection/filters.py` (configurable `FilterConfig`, wired `min_size_px`, fixed person AR), `detection/postprocess.py` (cast `conf` to Python `float`, optional `ocr_service=None`)
- [x] `[OCV]` Restore `detection/traffic_light.py` (`detect_traffic_light_color` from git `HEAD`)
- [x] `[OCV]` Restore `detection/ocr.py` (`AsyncOCRProcessor`, `upscale_roi`, `process_ocr_sync` from git `b82fea50`) with lazy `easyocr` import and clean shutdown
- [x] `[OCV]` Port `datasets/ops.py` (all 5 `fns.py` functions; fix `splitext`, ext filter, RNG seed, `val`/`valid`, `test_ratio`, structured result) + `datasets/yaml_io.py` + `datasets/validator.py`
- [x] `[Annot]` Port `annotation/class_map.py` (dict+list YAML loader, user-defined `ClassSchema` & `TaxonomyMap` profiles; zero hardcoded legacy classes)
- [x] `[Annot]` Port `annotation/yolo_codec.py` (5-col bbox + `>5`-col polygon read/write, float class IDs, bounds clamp, atomic save)
- [x] `[Annot]` Extract `annotation/merge.py` (`merge_annotations` IoU dedup) + `annotation/session.py` (`AnnotationStore`, explicit dirty tracking, class filter safe in video mode)
- [x] `[QA]` Unit tests for I/O, color, image ops, drawing, geometry, features, stereo, `yolo_codec`, `merge`, `filters`, `traffic_light`, `ocr`, `fns` ops, validator, and zero-Qt / zero-DL import guards

## Phase 3 — Annotation Studio (Manual + Configurable Class Manager) *(Complete)*
- [x] `[Annot]` Build `canvas_view.py` & `canvas_scene.py` (`QGraphicsView`/`QGraphicsScene`, aspect-ratio-preserving zoom/pan, crosshair overlay, native image-coord mapping)
- [x] `[Annot]` Build `items.py` (`BBoxItem`, 8 resize handles, `PolygonItem`, vertex handles, crisp non-clipped label badge using per-class colors)
- [x] `[Annot]` Build `tools.py` / `canvas_view.py` (Select/Move/Resize, BBox Draw, Polygon Draw, right-click delete with legacy toggle)
- [x] `[Annot]` Build `undo_commands.py` (`QUndoStack` for add/delete/move/resize/relabel/clear)
- [x] `[Annot]` Build `timeline_bar.py` (frame/video scrubber, play/pause, jump dialog replacing terminal `input()`, class filter bar)
- [x] `[Annot]` Build Class Manager panel (create/edit/delete classes, custom IDs, colors, import YOLO `data.yaml`, save/load JSON schemas)
- [x] `[Annot]` Wire `studio_widget.py` with **zero DL requirement** (Scenario B), explicit Save / Save All / `*` dirty indicators / discard confirmation, and optional Autosave toggle
- [x] `[QA]` `pytest-qt` tests verifying Scenario B works without YOLO/SAM 3, zoom/pan coord accuracy, undo/redo stacks, and dirty-flag save prompts

## Phase 4 — Optional YOLO & SAM 3 Integrations (Lazy, Modular) *(Core Complete)*
- [x] `[DL]` Build `models/registry.py` (lazy load, advisory VRAM warnings, user-controlled unload/release; does not block intentional concurrent runs)
- [x] `[DL]` Build `models/yolo_adapter.py` (optional primary/secondary dual routing, `predict`/`track`, local checkpoint guard) + `AIAssistPanel` current-frame runner *(batch Phase 1 UI worker deferred until live checkpoint testing)*
- [x] `[DL]` Implement `models/sam3_adapter.py` (`UltralyticsSAM3Backend` implementing `SegmentationBackend` protocol; asserts local checkpoint exists — zero auto-download; guards `clip` import before semantic mode; mask→polygon/bbox; OOM recovery)
- [x] `[DL]` Build `modules/sam_panel/` (device/FP16, text/auto prompt mode, polygon/bbox toggle, simplify epsilon, load/run/unload; shows `MissingCapabilityCard` if unavailable)
- [ ] `[Annot]` Wire interactive canvas `W` SAM 3 point/box prompting tool → emits editable `PolygonItem`/`BBoxItem` via `QUndoStack` *(deferred to interactive GPU session once SAM 3 checkpoint supplied)*
- [x] `[QA]` Tests verifying Scenarios C & D independently (missing-dep cards, guards, mask→polygon, mock backend off-thread UI tests)

## Phase 5 — Dataset Manager & Dependency/Environment Manager *(Complete)*
- [x] `[UI]` Build `modules/dataset_manager/` (zero DL deps; health validator report, `pyqtgraph` class distribution chart, seeded train/val/test splitter UI, conditional sampler, `data.yaml` load/save)
- [x] `[UI]` Build `modules/env_manager/` (discover venvs preserving symlinks & `uv`, conflict audit highlighting duplicate OpenCV wheels & Qt5/Qt6 mix, ROS `PYTHONPATH` warning, interpreter selector, `uv venv` creator)
- [x] `[QA]` Tests confirming Env Manager conflict detection + real venv probe and Dataset Manager audit/split/sample with zero DL deps

## Phase 6 — Inference Laboratory & Evaluation *(Complete)*
- [x] `[DL]` Port `evaluation/{matching,metrics,temporal,failure_log,visualize,export,runner}.py` (fix `ObjectTracker` FN continuity bug, add `class_aware=True` matching, deduplicate saved failure frames, clamp top label box, remove `NullOCRProcessor` workaround)
- [x] `[DL]` Build `modules/inference_lab/` (image/video modes, `mp4v` export, live `evaluate_sequence` runner, P/R/F1/temporal tables, clickable Failure Browser jumping straight into Annotation Studio)
- [x] `[QA]` Regression tests proving FN flicker/consistency bug fixed + headless evaluation + UI jump signal tests

## Phase 7 — Python IDE, CV Playground & Training Studio *(Complete)*
- [x] `[UI]` Build `modules/editor/` (multi-tab `QPlainTextEdit`, line numbers, syntax highlighter, run in selected venv via `SubprocessRunner`, console pane)
- [x] `[OCV]` Implement `pipeline/{nodes,runner,codegen}.py` (14 pure OpenCV/OrangeCV stages, per-stage timing, standalone Python script exporter)
- [x] `[UI]` Build `modules/playground/` (stage builder, dynamic parameter controls, side-by-side preview, Export to Python IDE; **zero PyTorch required**, Scenario G)
- [x] `[DL]` Implement `training/{config,metrics_log}.py` and independent `modules/training/` (subprocess launcher, live loss/mAP curves, feeds **real** `TrainingMetricsSnapshot` to Hardware Dashboard, Scenario E)
- [x] `[QA]` Tests verifying Scenarios A, E, G independently + Playground codegen execution + Python IDE runner + training metric parsers

## Phase 8 — Final Stabilisation, Integration, Feature Completeness & QA
- [x] `[Core]` Central `EnvironmentService` (`EnvironmentInfo`, symlink-safe probe, `PYTHONPATH=""` sanitization, live `environment_changed` sync across `CapabilityRegistry`, status bar, and all modules) — see [docs/ENVIRONMENT_MANAGER.md](docs/ENVIRONMENT_MANAGER.md)
- [x] `[YOLO]` Complete `orangecv.training.yolo_schema` & `YoloConfigWidget` (8 groups, `train`/`val`/`predict`/`export`, task-specific visibility, version reconciliation against installed `cfg/default.yaml`, unsupported parameter reporting, Save/Load/Duplicate/Compare/Reset/Inspect Effective Args) — see [docs/YOLO_CONFIG.md](docs/YOLO_CONFIG.md)
- [x] `[Data]` Complete `orangecv.datasets` & `DatasetManagerWidget` (create structure, health audit with corrupt-image/invalid-class/dimensions/formats, duplicate SHA-256 scan, paged lazy Browse & Preview, stratified/group split with Cancel, explicit Copy vs Move pairs with confirmation, Merge, Filter, Class Remap/Remove, Delete Stems, YOLO <-> COCO JSON) — see [docs/DATASET_MANAGER.md](docs/DATASET_MANAGER.md)
- [x] `[UI]` Theme polish for dark & light modes (`QTabWidget`, `QToolBox`, `QGroupBox`, `QCheckBox`, `QDoubleSpinBox`, `QSplitter`) and clean `MainWindow.closeEvent` resource cleanup
- [x] `[QA]` Phase 8 regression & integration test suites (`tests/test_phase8_env_sync.py`, `tests/test_phase8_yolo_config.py`, `tests/test_phase8_dataset_manager.py`) + `ruff` + `mypy`
- [ ] `[QA]` Measure and document peak VRAM (6 GB budget) across YOLO, EasyOCR, and SAM 3 when checkpoints are supplied
- [ ] `[QA]` Manual visual & X11 desktop acceptance testing by user (dark/light theme inspection, interactive GPU training/SAM 3 with local checkpoints)
