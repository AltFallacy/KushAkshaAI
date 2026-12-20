# KushakshaAI — Migration Plan (Pygame/OpenCV → PySide6 + OrangeCV)

> **Status:** Approved — Phase 0 In Progress (Snapshot Backup Completed in `legacy_backup/`)  
> **Legacy Reference (Read-Only):** `/home/sachinm/codingalright/tridentwork/frame_vid_annotator/Annotation_Sofftware-main/gh_dist`  
> **Target Project:** `/home/sachinm/codingalright/KushakshaAI`

---

## 1. Migration Strategy

1. **Non-Destructive Strangler Migration:**
   - Do **not** modify, move, or delete anything in `gh_dist`.
   - Note that `gh_dist` currently has uncommitted git changes (`Main.py` staged+unstaged, `detection_core.py` unstaged, `Main.py.bak` untracked). Before Stage 6 begins, recommend the user create a backup tag/branch or snapshot of `gh_dist` (do not run destructive git commands automatically).
2. **Parity First, Expansion Second:**
   - Extract and test pure logic inside `packages/orangecv` first, matching `gh_dist` behavior (plus targeted bugfixes documented in [COMPONENT_INVENTORY.md](file:///home/sachinm/codingalright/KushakshaAI/COMPONENT_INVENTORY.md)).
   - Build the PySide6 `QGraphicsView`/`QGraphicsScene` Annotation Studio on top of `orangecv`, achieving full parity with `Main.py` before enabling SAM 3, Playground, Training Dashboard, and Inference Lab.
3. **Strict Decoupling Gate:**
   - Automated test verifies importing `orangecv` never imports `PySide6`, `PyQt5`, or `pygame`.

---

## 2. File-Level Migration Map

| Legacy Source File | Legacy Symbols / Sections | Target File(s) in `KushakshaAI` | Migration Action |
|---|---|---|---|
| `detection_core.py` | `CLASS_ID_*`, `CONF_THRESHOLDS`, `MIN_PERSON_*`, `MIN_SIGN_SIZE`, `is_valid_detection` | `packages/orangecv/src/orangecv/detection/filters.py` + `core/config.py` | Refactor into configurable `FilterConfig` with legacy defaults; wire `MIN_SIGN_SIZE`. |
| `detection_core.py` | `compute_iou` | `packages/orangecv/src/orangecv/core/geometry.py` | Move verbatim + add clipping, bbox↔YOLO norm, mask↔polygon helpers. |
| `detection_core.py` | `process_detections_core` | `packages/orangecv/src/orangecv/detection/postprocess.py` | Cast `conf` to `float`, drop unused imports, add optional `ocr_service=None` & `filter_cfg=None`. |
| Git `HEAD:detection_core.py` | `detect_traffic_light_color` + HSV bounds | `packages/orangecv/src/orangecv/detection/traffic_light.py` | Restore cleanly from git history; add unit tests. |
| Git `b82fea50:detection_core.py` | `AsyncOCRProcessor`, `_upscale_roi`, `process_ocr_sync` | `packages/orangecv/src/orangecv/detection/ocr.py` | Restore with lazy `easyocr` import, thread-safety lock, clean `shutdown()`. |
| `fns.py` | `move_images_and_labels`, `copy_images_and_labels`, `contains_class`, `conditional_sample_copy`, `reorganize_dataset_split` | `packages/orangecv/src/orangecv/datasets/ops.py` | Port all 5 functions; fix `splitext` bug, ext filter, RNG seed, `val`/`valid` option, `test_ratio`, structured return values. |
| `Main.py` | `is_frame_folder`, `load_frame_list`, `skip_to_timestamp`, `handle_seek_video_time`, `format_timestamp` | `packages/orangecv/src/orangecv/media/sources.py` | Unify under `FrameSource` protocol (`ImageFolderSource`, `VideoSource`) + bounded LRU cache. |
| `Main.py` | `save_annotation`, `load_and_remap_labels` | `packages/orangecv/src/orangecv/annotation/yolo_codec.py` | Preserve 5-col YOLO format; add bounds clamp, atomic write, `>5`-col polygon read/write, float class IDs. |
| `Main.py` | `merge` / `DUPLICATE_IOU_THRESH` (`add_model_box`) | `packages/orangecv/src/orangecv/annotation/merge.py` | Extract pure function `merge_annotations(existing, incoming, iou_thresh)` using `core.geometry.compute_iou`. |
| `Main.py` + `eval_pipeline.py` | `data.yaml` load + `COCO_TO_PROJECT_MAP` | `packages/orangecv/src/orangecv/annotation/class_map.py` | Use `eval_pipeline`'s dict+list YAML loader; store named remap profiles (reconciling `Main.py` vs `eval_pipeline.py` maps!). |
| `Main.py` | `auto_annotate` (`M1`, `M2`, `Dual`) | `packages/orangecv/src/orangecv/models/yolo_adapter.py` + `registry.py` | Lazy per-model loading (saves VRAM), configurable `CUSTOM_CLASSES` set, `predict` & `track` methods. |
| `Main.py` | `FILTER_FOR_CLASS` | `packages/orangecv/src/orangecv/annotation/session.py` | Implement in `AnnotationStore` using `contains_class`; safe no-op or frame-scan warning in video mode. |
| `Main.py` | `AnnotationState`, `draw_detections`, `draw_hud`, Pygame loop, `render_frame_to_pygame`, `SCALE_CORR_*`/`OFFSET_*` | `src/kushaksha_ide/modules/annotation/{studio_widget,canvas_view,canvas_scene,items,tools,undo_commands,timeline_bar}.py` | Full rewrite onto PySide6 `QGraphicsView`/`QGraphicsScene` + `QUndoStack` + `QThreadPool`. |
| `eval_pipeline.py` | `match_predictions_to_gt` | `packages/orangecv/src/orangecv/evaluation/matching.py` | Add `class_aware: bool = True` option; keep duplicate tracking. |
| `eval_pipeline.py` | `compute_frame_metrics`, `filter_predictions_by_conf`, `accumulate_*`, `build_per_*`, `categorize_by_size` | `packages/orangecv/src/orangecv/evaluation/metrics.py` | Port verbatim with typed configs & docstrings; add mAP later. |
| `eval_pipeline.py` | `ObjectTracker` | `packages/orangecv/src/orangecv/evaluation/temporal.py` | **Fix FN synthetic ID bug** so consistency/flicker reflect real frame continuity. |
| `eval_pipeline.py` | `FailureLogger` | `packages/orangecv/src/orangecv/evaluation/failure_log.py` | Deduplicate saved failure frame snapshots per frame index. |
| `eval_pipeline.py` | `export_results`, `_write_csv_fallback`, `_to_row_list` | `packages/orangecv/src/orangecv/evaluation/export.py` | Port cleanly with optional pandas. |
| `eval_pipeline.py` | `draw_eval_frame` | `packages/orangecv/src/orangecv/evaluation/visualize.py` | Port with top-edge label clamping fix. |
| `eval_pipeline.py` | `main()` | `packages/orangecv/src/orangecv/evaluation/runner.py` + `src/kushaksha_ide/modules/inference_lab/` | Expose callable `evaluate_sequence(...)` + CLI + PySide6 UI. |
| `practice.py` | `parse_time_to_seconds` | `packages/orangecv/src/orangecv/media/timecode.py` | Clean helper with narrow exception handling. |
| `practice.py` | `cv2.VideoWriter` setup | `packages/orangecv/src/orangecv/media/writer.py` | Context-managed video writer. |
| `practice.py`, `Main.py.bak` | OpenCV HighGUI loops | *Not migrated (retired)* | Superseded by PySide6 UI. |

---

## 3. Pygame → PySide6 (`QGraphicsView`/`QGraphicsScene`) Migration Design

| Legacy Pygame Mechanism | New PySide6 Mechanism | Concrete Advantage |
|---|---|---|
| `pygame.display.set_mode` + `render_frame_to_pygame` (BGR→RGB→bytes→stretched surface) | `QGraphicsView` + `QGraphicsScene` + `QGraphicsPixmapItem` (via zero-copy-friendly `QImage(..., Format_RGB888)` holding buffer ref) | Aspect-ratio-preserving `fitInView`, crisp vector overlays at any zoom level, hardware-friendly partial repaints |
| Manual `scale_x`/`scale_y` + `SCALE_CORR_X/Y` + `OFFSET_X/Y` drift calibration | `view.mapToScene(event.position().toPoint())` in native image pixel coords `[0..W, 0..H]` | **Zero cursor drift** regardless of window resize, DPI scaling, or zoom |
| `cv2.rectangle` / `cv2.putText` redrawn on `frame.copy()` every tick | Persistent `BBoxItem` (`QGraphicsRectItem`) & `PolygonItem` (`QGraphicsPolygonItem`) with handles & crisp Qt text badges | Instant selection, hover highlight, dragging, vertex editing, no pixel redraw of full 4K frame on mouse move |
| `while running:` loop blocking on `model.predict()` | `QThreadPool` + `QRunnable` emitting `progress`, `frame_ready`, `finished`, `error` signals | UI stays 100% responsive during batch Phase 1, SAM 3 inference, or OCR |
| Blocking terminal `input(" >> ")` for `G` (Go To) | Non-blocking `QInputDialog` / inline jump box on timeline bar | No frozen window or terminal dependency |
| `manual_boxes.pop()` single-list undo | `QUndoStack` with `AddAnnotationCmd`, `DeleteAnnotationCmd`, `ModifyGeometryCmd`, `ChangeClassCmd`, `ClearFrameCmd`, `ReplaceFrameCmd` | Full multi-step Undo (`Ctrl+Z`) / Redo (`Ctrl+Y`) including deletes & erases |
| `pygame.K_*` ad-hoc handling with silent auto-save | `QAction` + `QShortcut` registry (with **Legacy Keymap Preset** matching `Main.py` & configurable remapping) + explicit Dirty-Flag / Autosave toggle | Prevents accidental overwrites; resolves `README.md` vs `Main.py` shortcut conflicts |

### Keyboard Shortcut Reconciliation Table

| Action | `Main.py` (Current) | `README.md` (Old) | Proposed Default (Legacy Preset) |
|---|---|---|---|
| Prev / Next Frame | `←` / `→` | `←` / `→` | `←` / `→` |
| Skip ±`SEEK_STEP` / ±`SEEK_TIME` | `A` / `D` | `A` / `D` | `A` / `D` |
| Jump ±100 frames / ±30s | `Shift+←` / `Shift+→` | `Shift+←` / `Shift+→` | `Shift+←` / `Shift+→` |
| Save Current Frame | `S` or `Space` | `S` or `Space` | `Ctrl+S` / `S` (Explicit save default; `Space` plays/pauses video; optional autosave OFF) |
| Select Class 0–9 | `0`–`9` | *listed as % seek* | `0`–`9` (class); `%` jump moved to Timeline / `Alt+0..9` |
| Cycle Class | `C` | `C` | `C` |
| Run Custom M1 / Base M2 / Dual | `M` / `B` / `N` | `N` (single) | `M` / `B` / `N` (plus toolbar buttons) |
| Undo / Redo | `U` (pop last only) | `U` | `Ctrl+Z` / `U` (Undo), `Ctrl+Y` (Redo) |
| Erase All Boxes | `E` | `E` | `E` (undoable via `QUndoStack` + confirm option) |
| Skip Frame (No Save) | `X` | *undocumented* | `X` |
| Go To Frame / Time | `G` (terminal input) | `G` | `G` (Qt dialog) |
| Toggle HUD / Overlay | `H` | *undocumented* | `H` |
| Fullscreen | `F` | `F` | `F11` / `F` |
| BBox / Polygon / Select / SAM3 Tool | *N/A* | *N/A* | `R` / `P` / `V` / `W` |

---

## 4. Compatibility Matrix & Risk Mitigations

| Stack Pair / Factor | Risk Found in Audit | Severity | Mitigation |
|---|---|---|---|
| **OpenCV Wheels in `dev_main/.venv`** | **3 conflicting OpenCV packages installed simultaneously:** `opencv-python 4.11.0.86`, `opencv-contrib-python 5.0.0.93`, `opencv-python-headless 5.0.0.93`. Importing `cv2` can load unpredictable ABI/Qt plugin behavior. | **Critical** | Create a **fresh dedicated `.venv` for KushakshaAI** (via `uv`) with **exactly ONE** OpenCV distribution (prefer `opencv-python-headless` to prevent OpenCV's bundled Qt5/xcb plugins from colliding with PySide6!). |
| **PyQt5 vs PySide6** | System Python and `dev_main/.venv` have `PyQt5 5.15.10`. Importing both Qt5 and Qt6 bindings in one process segfaults. | **High** | Isolate KushakshaAI in its own venv containing **only `PySide6`** (no PyQt5). |
| **OpenCV bundled Qt vs PySide6 (`xcb`)** | `opencv-python` (GUI wheel) ships its own `libqxcb.so` / `QT_QPA_PLATFORM_PLUGIN_PATH`, crashing PySide6 on Linux X11 (`DISPLAY=:1`). | **High** | Use **`opencv-python-headless`** inside the IDE venv! (PySide6 renders all images/video; OpenCV HighGUI is not needed.) Verified `libxcb-cursor0` is already installed on Ubuntu 24.04.5. |
| **Pygame + PySide6** | Both initialize SDL/X11 event loops; running Pygame inside a PySide6 process conflicts with window focus & thread ownership. | **Medium** | **Do not install or import `pygame` in `KushakshaAI`.** Legacy `gh_dist` runs in its old `tridentwork/.venv` only. |
| **6 GB VRAM (RTX 3050 Laptop)** | Dual YOLO (`yolo26l.pt` + custom) + SAM 3 + EasyOCR + PyTorch training easily exceed 6144 MiB VRAM → CUDA OOM. | **High** | Lazy `ModelRegistry` with explicit unload/evict, FP16 inference, configurable max-concurrent-models (default `1`), training strictly in subprocesses, and graceful CPU fallback. |
| **NumPy 2.x (`2.5.4` in `tridentwork/.venv`)** | Older `easyocr 1.7.2` or C-extensions may emit warnings or break on NumPy ≥ 2.0 / 2.5 if unpinned. | **Medium** | Pin tested version ranges in `pyproject.toml` and smoke-test `easyocr`, `ultralytics`, `opencv-python-headless`, and `torch` together inside the new venv before locking. |
| **OpenCV 5.0 (`5.0.0.93` in `tridentwork/.venv`)** | OpenCV 5.x is major-version newer than 4.x used by many Ultralytics/EasyOCR tutorials; API deprecations possible. | **Medium** | Explicitly verify APIs (`cv2.findContours`, `cv2.approxPolyDP`, `cv2.VideoCapture`, `cv2.VideoWriter`) in `orangecv` tests; allow pinning `opencv-python-headless<5` if regressions appear. |
| **SAM 3 Weights & API Stability** | `ultralytics 8.4.48` includes `SAM3Predictor` / `SAM3SemanticPredictor` / `SAM3VideoPredictor`, but **no SAM 3 weights exist locally** and Ultralytics SAM 3 internals evolve rapidly. | **Medium** | Wrap behind `SegmentationBackend` protocol with clean import guards; do not hard-couple IDE UI to Ultralytics internal paths. Note Hugging Face/Meta gating may apply when downloading official SAM 3 weights. |
| **PyTorch 2.11 + CUDA 12.8 vs Driver 620.70.10** | Works (`torch.cuda.is_available() == True` verified in both `tridentwork` venvs; CUDA UMD 13.5 supports cu128 backward compatibility). | **Low** | Keep cu128 index pinning; expose CUDA diagnostics in Env Manager. |
| **Mixed CRLF/LF line endings** | `detection_core.py` and `practice.py` use `\r\n` while `Main.py`, `eval_pipeline.py`, `fns.py` use `\n`. | **Low** | Normalize new files in `KushakshaAI` to LF via `.editorconfig` / `pyproject.toml`. |

---

## 5. Module Dependency DAG

```mermaid
flowchart LR
    Core["orangecv.core"]
    Media["orangecv.media"]
    Annot["orangecv.annotation"]
    Detect["orangecv.detection"]
    Datasets["orangecv.datasets"]
    Eval["orangecv.evaluation"]
    Models["orangecv.models"]
    Pipe["orangecv.pipeline"]
    Train["orangecv.training"]
    IDEShell["kushaksha_ide.core + ui"]
    IDEMods["kushaksha_ide.modules.*"]

    Core --> Media & Annot & Detect & Pipe
    Annot --> Datasets
    Core & Detect --> Eval
    Core & Detect --> Models
    Models & Annot --> Eval
    IDEShell --> IDEMods
    Core & Media & Annot & Detect & Datasets & Eval & Models & Pipe & Train --> IDEMods
```

- **Zero cycles** between `orangecv` subpackages.
- **Zero reverse edges** from `orangecv` back to `kushaksha_ide`.

---

## 6. Revised Phased Rollout & Verification Gates

> **Revised Order:** Phase 1 prioritizes the **application shell, navigation, theme, project/workspace management, settings, capability registry, and hardware monitoring foundations** so every workflow module mounts cleanly and lazily without forcing unrelated dependencies.

| Phase | Deliverable | Gate Criteria (Must Pass Before Next Phase) |
|---|---|---|
| **0 — Baseline & Env** *(Done)* | Snapshot backup of `gh_dist`, fresh `uv` venv (`PySide6` + `opencv-python-headless` + core `orangecv`, DL deps as extras), `pyproject.toml`, `core/types.py`, SAM 3 API verification | 11/11 `pytest` green; `ruff` & `mypy` clean; zero-Qt guard passes |
| **1 — Core App Shell & Foundations** | App bootstrap, `MainWindow` + sidebar navigation + lazy `ModuleHost`, dark/light theme, `ProjectManager`/`ProjectWorkspace`, `AppSettings`, zero-import `CapabilityRegistry`, `HardwareMonitorService` + standalone Hardware Monitoring Dashboard foundation, `QThreadPool`/`QProcess` job runner | Offscreen `pytest-qt` passes; Scenarios F & H work with no DL deps & no NVML; zero optional DL imports on startup |
| **2 — `orangecv` Headless Core & Legacy Ports** | `core/{config,geometry,image_ops}`, `media`, `annotation` (det/seg codec, merge, class map, dirty session), `detection` (filters, postprocess, restored TL color & optional OCR), `datasets` (`fns.py` hardened) | Unit tests green; zero-Qt & zero-DL import guards pass; parity on sample YOLO labels |
| **3 — Annotation Studio (Manual + BBox Parity)** | `QGraphicsView`/`QGraphicsScene`, zoom/pan, bbox & polygon manual editing, `QUndoStack`, explicit Save/Save All/discard prompts, Class Manager UI, timeline bar | Scenarios B works with **zero** YOLO/SAM 3 installed; no cursor drift under resize/DPI |
| **4 — Optional YOLO & SAM 3 Integrations** | `ModelRegistry` (advisory VRAM warning, user-controlled unload), `YOLOAdapter` (optional Phase 1/M1/M2/dual), `UltralyticsSAM3Backend` (no auto-download, `clip` guard) + prompt panels | Scenarios C & D work independently with clear missing-dependency UI when absent |
| **5 — Dataset Manager & Dependency/Env Manager** | Dataset health audit, stats, seeded splitter, `data.yaml` editor; venv/`uv` scanner, conflict audit (duplicate OpenCV wheels, Qt5/Qt6), interpreter selector | Works with zero DL deps; detects `dev_main/.venv` OpenCV conflict |
| **6 — Inference Laboratory & Evaluation** | Fixed `ObjectTracker`, class-aware matching, `evaluate_sequence`, interactive Failure Browser, video export | Unit tests prove FN flicker/consistency bug fixed; links straight to Annotation Studio |
| **7 — Python IDE, CV Playground & Training Studio** | Tabbed Python editor + subprocess runner; OpenCV/OrangeCV Playground + codegen (Scenario G); independent Training Studio (Scenario E) streaming **real** metrics to Hardware Dashboard | Scenarios A, E, G verified independently |
| **8 — Documentation, Benchmarks & Packaging** | Peak VRAM measurements on RTX 3050 (6 GB), user guide, shortcut sheet, API docs | Full `pytest`, `ruff`, `mypy` green |
