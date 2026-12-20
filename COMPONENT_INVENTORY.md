# KushakshaAI — Component Inventory & Migration Audit

> **Audit Date:** 2026-12-19  
> **Audited Repository:** `/home/sachinm/codingalright/tridentwork/frame_vid_annotator/Annotation_Sofftware-main/gh_dist`  
> **Total Audited Lines:** 3,956 lines across 7 tracked/untracked files (excluding `.git/` and `__pycache__/`)  
> **Target Workspace:** `/home/sachinm/codingalright/KushakshaAI` (empty directory at audit time)  
> **Syntax Check:** All 5 `.py` files pass Python AST parsing (`ast.parse` OK).

---

## 1. Repository File Inventory

| File | Lines | Status in Git | Primary Role | UI Toolkit |
|---|---:|---|---|---|
| `Main.py` | 845 | Modified (staged **and** unstaged) | Current active app entry point — 2-phase YOLO auto-annotation & interactive bbox review | Pygame + OpenCV |
| `Main.py.bak` | 797 | Untracked | Backup of pre-Pygame `Main.py` using OpenCV HighGUI (`cv2.imshow` + trackbar) | OpenCV HighGUI |
| `detection_core.py` | 139 | Modified (unstaged; CRLF) | YOLO detection filtering, IoU calculation, COCO→Project class remapping | None (headless) |
| `eval_pipeline.py` | 1,169 | Committed (`6a233577`) | CLI video/folder perception evaluation pipeline (metrics, tracking, failure log, export) | Optional OpenCV |
| `fns.py` | 186 | Committed (`0c13c8c6`) | Standalone YOLO dataset file utilities (move, copy, sample, split) | None (headless) |
| `practice.py` | 586 | Committed (`6a233577`; CRLF) | Legacy prototype combining OpenCV HighGUI, EasyOCR, YOLO tracking, video recording | OpenCV HighGUI |
| `README.md` | 235 | Committed (`6a233577`) | User guide (out of sync with current `Main.py` and `detection_core.py`) | N/A |

### Notable Git History & Uncommitted State
- `gh_dist` has **uncommitted changes**: `Main.py` is both staged and unstaged; `detection_core.py` is unstaged; `__pycache__/detection_core.cpython-312.pyc` is tracked & modified; `Main.py.bak` and `__pycache__/Main.cpython-312.pyc` are untracked.
- **Git-history-only code worth preserving:**
  - Commit `b82fea50:detection_core.py` contained `AsyncOCRProcessor`, `_upscale_roi`, and `process_ocr_sync`.
  - Commit `HEAD` (`6a233577`):`detection_core.py` contained `detect_traffic_light_color` and HSV range constants (`TL_RED_LOWER1/UPPER1/LOWER2/UPPER2`, `TL_YELLOW_LOWER/UPPER`, `TL_GREEN_LOWER/UPPER`).
  - Both sets of functions were removed in later edits without updating `practice.py`, `eval_pipeline.py`, or `README.md`.

---

## 2. Stage 1 Audit Summary (12 Required Areas)

1. **Existing Entry Points:** `Main.py:main()` (active annotator), `eval_pipeline.py:main()` (CLI evaluator with `argparse`), `practice.py:main()` (legacy broken prototype). `fns.py` has library functions only (no `__main__`).
2. **Pygame UI Architecture:** `Main.py` initializes `pygame.display.set_mode((init_w, init_h), pygame.RESIZABLE)` inside a single synchronous `while running:` loop capped at `clock.tick(60)`. Rendering uses OpenCV to draw boxes/HUD onto a full `frame.copy()`, converts BGR→RGB, copies bytes into `pygame.image.frombuffer`, stretches to `(win_w, win_h)` without preserving aspect ratio, and calls `pygame.display.flip()`. No widgets, dialogs, menus, or background worker threads exist.
3. **OpenCV Integration:** Used for image I/O (`cv2.imread`, `cv2.imwrite`), video I/O (`cv2.VideoCapture`, `cv2.VideoWriter` in `practice.py`), color conversion (`BGR2RGB`, `BGR2HSV`), drawing overlays (`cv2.rectangle`, `cv2.putText`, `cv2.line`, `cv2.circle`), and legacy HighGUI (`practice.py`, `Main.py.bak`, optional `--visualize` in `eval_pipeline.py`).
4. **Image Loading & Processing:** `is_frame_folder()` / `load_frame_list()` glob `.jpg/.jpeg/.png/.bmp/.tiff/.webp` (lower + upper case, sorted). Frames are read directly from disk on every seek/navigation with **no caching** and **no `None`-guard** in several Phase 2 paths.
5. **Annotation Functionality:** Two-phase workflow: Phase 1 batch auto-annotation (single custom M1, single base COCO M2, or Dual M1+M2 with IoU dedup merge); Phase 2 interactive review (draw bbox, right-click delete, cycle/select class `0-9`/`C`, undo last add `U`, erase all `E`, re-run M1/M2/Dual on frame `M`/`B`/`N`, skip frame without save `X`, jump to frame/timestamp `G` via blocking terminal `input()`).
6. **Bounding-Box & Polygon Implementations:**
   - **Bounding boxes:** Implemented as pixel tuples `(x1, y1, x2, y2)` in memory and normalized YOLO 5-column format (`cls cx cy w h`) on disk.
   - **Polygons:** **NOT implemented anywhere in the codebase.** Calling `Main.py:load_and_remap_labels()` on a YOLO segmentation polygon file (`>5` values per line) crashes with `ValueError: too many values to unpack (expected 5)`.
7. **YOLO Annotation Support:** Reads/writes 5-column normalized `.txt` files; loads `data.yaml` class mappings (`dict` only in `Main.py`, both `dict` and `list` in `eval_pipeline.py`); supports `COCO_TO_PROJECT_MAP` remapping; uses `ultralytics.YOLO` (`predict` in `Main.py`, `track` with `botsort.yaml` in `eval_pipeline.py` and `practice.py`).
8. **Dataset Handling:** `fns.py` provides move, copy, class-presence check, conditional random sampling by class, and random 80/20 train/valid split. No test split, no seed, no stratification, no validation/health checks, no `data.yaml` writer.
9. **Existing Utility/Wrapper Libraries:** `detection_core.py` (filtering, IoU, detection result parsing), `eval_pipeline.py` (matching, P/R/F1, size buckets, temporal metrics, failure logging, CSV/JSON export), `fns.py` (file ops). No package structure (`__init__.py`, `pyproject.toml`, `tests/`).
10. **Dependencies & Versions:** See [DEPENDENCIES.md](file:///home/sachinm/codingalright/KushakshaAI/DEPENDENCIES.md) for full audited versions across system Python, `tridentwork/.venv`, and `tridentwork/dev_main/.venv`.
11. **Existing Reusable Components:** Most of `detection_core.py`, `fns.py`, `eval_pipeline.py` (sections 1–7 & 8's OpenCV drawer), `Main.py`'s annotation merge/codec/YAML/media logic, `practice.py`'s `parse_time_to_seconds`, and git-history `AsyncOCRProcessor` + `detect_traffic_light_color`.
12. **Missing Functionality:** PySide6 IDE, Python code editor, OrangeCV standalone package, `QGraphicsView`/`QGraphicsScene` canvas, zoom/pan, bbox move/resize/relabel, polygon annotation & editing, multi-action undo/redo, SAM 3 integration, CV Playground, PyTorch training dashboard, Dataset Manager UI & validation, Python Environment Manager, Inference Lab UI, automated tests, and project config management.

---

## 3. Verified External Paths & Assets

From `Main.py` lines 28–39 (checked read-only):

| Config Variable | Path | Status on Disk |
|---|---|---|
| `INPUT_PATH` | `/home/sachinm/Pictures/tl_resized/images` | **EXISTS** |
| `ANNOTATION_DIR` | `/home/sachinm/Pictures/tl_resized/labels` | **EXISTS** |
| `MODEL_PATH` | `/home/sachinm/codingalright/tridentwork/runs/finetune_jul26/weights/best.pt` | **MISSING** (`tridentwork/runs` does not exist) |
| `DATA_YAML_PATH` | `/home/sachinm/dataset/traffic_sign_custom/data.yaml` | **MISSING** |
| `BASE_MODEL_PATH` | `yolo26l.pt` (relative to `gh_dist`) | **MISSING** locally (auto-download configured) |
| EasyOCR local cache | `/home/sachinm/codingalright/easyocr_models` | **EXISTS** (`english_g2_jpqd.onnx` + `.yaml`) |

> **Unverifiable items (not assumed):** Whether `best.pt`, `data.yaml`, or `yolo26l.pt` weights are stored under a different path/drive; exact contents of `/home/sachinm/Pictures/tl_resized/labels` (not inspected to avoid unnecessary data crawling).

---

## 4. Stage 2 Component Classification Matrix

Categories:
- **Reusable Without Modification** — Clean, standalone, correct logic usable as-is (may be placed inside a module file).
- **Reusable With Modifications** — Sound core logic requiring bugfixes, decoupling, typing, or config extraction.
- **Must Be Rewritten** — Tightly coupled to Pygame / OpenCV HighGUI / global state / broken assumptions.
- **New Functionality Required** — Does not exist yet in `gh_dist`.

### 4.1 `detection_core.py` (and Git History)

| Component | Source Location | Classification | Rationale & Required Changes |
|---|---|---|---|
| Class ID constants (`CLASS_ID_PERSON..TRAFFIC_CONE`) & `CONF_THRESHOLDS` | `detection_core.py:10-34` | **Reusable with modifications** | Move from hardcoded constants into configurable `FilterConfig` / `RemapProfile` with these values as the default preset. |
| `MIN_PERSON_HEIGHT`, `MIN_PERSON_AR_MIN`, `MIN_PERSON_AR_MAX`, `MIN_SIGN_SIZE` | `detection_core.py:37-43` | **Reusable with modifications** | Preserve fixed AR logic (`0.20–1.20`). Note `MIN_SIGN_SIZE = 18` is currently unused — wire into `is_valid_detection` for `CLASS_ID_TRAFFIC_SIGN`. |
| `is_valid_detection(cls_id, conf, w, h, ar)` | `detection_core.py:45-57` | **Reusable with modifications** | Accept optional `FilterConfig` instead of reading module globals; keep existing threshold & person AR rules as default. |
| `compute_iou(box1, box2)` | `detection_core.py:60-76` | **Reusable without modification** | Correct standard IoU implementation; make it the single shared helper (remove duplicate `Main.py:compute_box_iou`). |
| `process_detections_core(...)` | `detection_core.py:79-139` | **Reusable with modifications** | Remove unused `cv2`/`np`/`Thread` imports; cast `conf` from `np.float32` to Python `float`; accept optional `filter_cfg` and `ocr_service` (fixes interface mismatch with `eval_pipeline.py` & `practice.py`). |
| `detect_traffic_light_color(hsv_frame, box)` + HSV ranges | Git `HEAD:detection_core.py` | **Reusable with modifications** | Restore into `orangecv.detection.traffic_light`; verify HSV bounds as configurable preset. |
| `AsyncOCRProcessor`, `_upscale_roi`, `process_ocr_sync` | Git `b82fea50:detection_core.py` | **Reusable with modifications** | Restore into `orangecv.detection.ocr`; guard optional `easyocr` import, add clean shutdown/thread-safety. |

### 4.2 `Main.py` & `Main.py.bak`

| Component | Source Location | Classification | Rationale & Required Changes |
|---|---|---|---|
| `is_frame_folder(path)` & `load_frame_list(folder)` | `Main.py:85-104` | **Reusable with modifications** | Deduplicate against `eval_pipeline.py`; wrap in `ImageFolderSource` class implementing `FrameSource` protocol. |
| `format_timestamp(ms)` | `Main.py:227-231` | **Reusable without modification** | Pure utility; move to `orangecv.media` or IDE formatting helper. |
| `skip_to_timestamp` / `handle_seek_video_time` | `Main.py:233-234, 307-314` | **Reusable with modifications** | Encapsulate inside `VideoSource` with safe bounds checking and `cap.isOpened()` guards. |
| `compute_box_iou(boxA, boxB)` | `Main.py:214-225` | **Must be rewritten** (remove duplicate) | Redundant duplicate of `detection_core.compute_iou`; replace all calls with `orangecv.core.geometry.compute_iou`. |
| `save_annotation(img_path, manual_boxes, frame)` | `Main.py:135-165` | **Reusable with modifications** | Core YOLO normalized math preserved; add bounds clamping, atomic writes (temp+replace), polygon support, safe optional frame image copy, and proper video-frame export instead of saving bare `"video_frame_{ms}.txt"`. |
| `load_and_remap_labels(img_path, frame_shape)` | `Main.py:167-212` | **Reusable with modifications** | Fix crash on polygon lines (`>5` values); actually support optional class remapping or rename; fix inline duplication in Phase 2 (`Main.py:580-595`). |
| `load_data_yaml` inline block | `Main.py:377-386` | **Reusable with modifications** | Replace with `eval_pipeline.py`'s dict+list handler inside `orangecv.annotation.class_map`. |
| `auto_annotate` merge/dedup & dual-model routing (`M1`/`M2`/`Dual`) | `Main.py:405-479` | **Reusable with modifications** | Preserve exact merge/IoU dedup & `CUSTOM_CLASSES` routing logic; move into `orangecv.annotation.merge` + `orangecv.models.yolo_adapter`; load only requested model(s) lazily! |
| Targeted review filter (`FILTER_FOR_CLASS`) | `Main.py:348-365` | **Reusable with modifications** | Preserve feature; fix `NameError` crash in video mode and support float class IDs via `fns.contains_class`. |
| `AnnotationState` global singleton | `Main.py:107-133` | **Must be rewritten** | Replace global mutable singleton with `AnnotationStore` (in `orangecv`) + `QUndoStack` + canvas controller state (in PySide6). |
| `draw_detections` & `draw_hud` | `Main.py:236-294` | **Must be rewritten** | Replaced by `QGraphicsScene` items (`BBoxItem`, `PolygonItem`, crosshair overlay) and native Qt toolbar/status/timeline widgets. Keep OpenCV drawing only for headless video export (`orangecv.evaluation.visualize`). |
| `render_frame_to_pygame`, Pygame event loop, resize/fullscreen, `SCALE_CORR_*`/`OFFSET_*` hacks | `Main.py:296-305, 389-403, 494-841` | **Must be rewritten** | Entire Pygame loop replaced by PySide6 `QGraphicsView`/`QGraphicsScene` + `QThreadPool` Phase 1 worker + native Qt shortcuts & `QInputDialog` (eliminating blocking terminal `input()`). |
| Hardcoded config block | `Main.py:15-82` | **Must be rewritten** | Replace with validated `ProjectConfig` / workspace YAML + UI settings dialogs. |
| `Main.py.bak` | `Main.py.bak` (entire file) | **Must be rewritten** (archive only) | Pre-Pygame OpenCV HighGUI backup; only historical reference for `CLASS_REMAPPING` example dict (`'5':'2'`, `'7':'2'`). |

### 4.3 `eval_pipeline.py`

| Component | Source Location | Classification | Rationale & Required Changes |
|---|---|---|---|
| `NullOCRProcessor` / `_NullOCRReader` | `eval_pipeline.py:43-71` | **Must be rewritten** (obsolete) | Temporary workaround for broken `detection_core` signature; remove once `ocr_service=None` is optional. |
| `is_frame_folder` / `load_frame_list` | `eval_pipeline.py:133-148` | **Reusable with modifications** | Deduplicate into `orangecv.media.sources`. |
| `load_gt_labels` | `eval_pipeline.py:151-184` | **Reusable with modifications** | Deduplicate into `orangecv.annotation.yolo_codec.load_yolo_labels` (add polygon + float class ID support). |
| `load_class_names(yaml_path)` | `eval_pipeline.py:187-208` | **Reusable with modifications** | Better than `Main.py` (supports `dict` & `list`); move to `orangecv.annotation.class_map` and drop hardcoded fallback silently masking errors. |
| `match_predictions_to_gt(...)` | `eval_pipeline.py:216-279` | **Reusable with modifications** | Good greedy 1-to-1 + duplicate detection logic; **add optional `class_aware=True`** flag (currently matches boxes regardless of class ID!). |
| `compute_frame_metrics`, `filter_predictions_by_conf`, `accumulate_*`, `build_per_*` | `eval_pipeline.py:287-443` | **Reusable without modification** | Pure, clean math; move into `orangecv.evaluation.metrics` (add type hints + mAP later). |
| `categorize_by_size` | `eval_pipeline.py:383-394` | **Reusable with modifications** | Parameterize `SMALL_THRESH`/`MEDIUM_THRESH` instead of globals. |
| `ObjectTracker` | `eval_pipeline.py:464-599` | **Reusable with modifications** | **Fix critical bug:** FN objects get synthetic per-frame IDs (`fn_{frame_idx}_{id(g)}`), so real track IDs only ever record `True` flags (`consistency` always `1.0`, `flicker_count` always `0`). Track real track continuity across missed frames using frame-level track gaps and/or GT-to-track association. |
| `FailureLogger` | `eval_pipeline.py:615-694` | **Reusable with modifications** | Parameterize thresholds; avoid writing duplicate `.jpg` files when multiple failure types trigger on the same frame. |
| `_try_import_pandas`, `_write_csv_fallback`, `_to_row_list`, `export_results` | `eval_pipeline.py:702-780` | **Reusable without modification** | Clean JSON/CSV export with graceful no-pandas fallback. |
| `draw_eval_frame` | `eval_pipeline.py:798-872` | **Reusable with modifications** | Keep for headless video/failure-frame rendering; clamp label box when `y1 < th + 6`. |
| `main()` CLI orchestrator & config | `eval_pipeline.py:77-125, 880-1165` | **Reusable with modifications** | Refactor into callable `evaluate_sequence(...)` API consumed by both CLI and Inference Lab UI. Reconcile `COCO_TO_PROJECT_MAP` with `Main.py`! |

### 4.4 `fns.py`

| Component | Source Location | Classification | Rationale & Required Changes |
|---|---|---|---|
| `contains_class(label_file, target_class)` | `fns.py:32-49` | **Reusable without modification** | Handles int & float class IDs cleanly; wrap with UTF-8 encoding & reuse in targeted review filter. |
| `move_images_and_labels` / `copy_images_and_labels` | `fns.py:5-30` | **Reusable with modifications** | Fix `i.split('.')[0]` bug → `os.path.splitext(i)[0]`; filter by image extensions; skip directories; return structured operation report instead of only `print`. |
| `conditional_sample_copy` | `fns.py:52-105` | **Reusable with modifications** | Add optional RNG `seed`, image extension filter, and return copied count/paths. |
| `reorganize_dataset_split` | `fns.py:107-185` | **Reusable with modifications** | Support configurable `val`/`valid` folder name, optional `test_ratio`, RNG `seed`, optional class stratification, and collision guard. |

### 4.5 `practice.py`

| Component | Source Location | Classification | Rationale & Required Changes |
|---|---|---|---|
| `parse_time_to_seconds(time_str)` | `practice.py:150-163` | **Reusable without modification** | Clean helper parsing `SS`, `MM:SS`, `HH:MM:SS` (replace bare `except:` with `except (ValueError, TypeError):`). |
| `cv2.VideoWriter` recording snippet | `practice.py:336-342` | **Reusable with modifications** | Move into `orangecv.media.writer`. |
| Everything else (OpenCV HighGUI loop, duplicate `AnnotationState`, broken OCR call) | `practice.py` | **Must be rewritten** (superseded) | Older prototype superseded by `Main.py` and the new PySide6 Annotation Studio / Inference Lab. |

### 4.6 New Functionality Required (Not Present in `gh_dist`)

| Subsystem | New Components Needed |
|---|---|
| Package & Config | `pyproject.toml`, `orangecv` standalone package, `ProjectConfig` YAML schema, `pytest` suite |
| PySide6 IDE Shell | `MainWindow`, docks, perspectives, dark/light theme, Command Palette, `QSettings`, `QThreadPool`/`QProcess` job runner |
| Python Code Editor | Tabbed `QPlainTextEdit` editor, line numbers, syntax highlighter, run-in-selected-env console |
| Annotation Studio | `QGraphicsView`/`QGraphicsScene` canvas, zoom/pan, `BBoxItem`, `PolygonItem`, vertex editing, move/resize/relabel, `QUndoStack`, timeline scrubber, non-blocking Phase 1 worker |
| SAM 3 Integration | `SAM3Adapter` (point/box/text/video prompts via Ultralytics 8.4.x `sam3` module), mask→polygon & mask→bbox, prompt panel UI |
| CV Playground | Pure `orangecv.pipeline` nodes, DAG runner, live split/wipe preview, Python code export |
| PyTorch Training Dashboard | Subprocess training launcher, live loss/mAP/LR plots, checkpoint browser, VRAM monitor |
| Dataset Manager | Health validator, class/size stats charts, `data.yaml` editor, split/sample GUI |
| Env Manager | Venv/`uv` discovery, package/CUDA/OpenCV conflict detector, interpreter selector |
| Inference Lab | Interactive single/batch/video inference, model comparison, `eval_pipeline` GUI, clickable failure browser |

---

## 5. Catalog of Existing Bugs & Contradictions Found

| # | Severity | Location | Finding |
|---|---|---|---|
| 1 | **High** | `eval_pipeline.py:1018`, `practice.py:377,406` vs `detection_core.py:79` | **Runtime crash:** Both callers expect `AsyncOCRProcessor` and `ocr_processor=`/`ocr_sign_history=` args removed from `detection_core.py`. |
| 2 | **High** | `eval_pipeline.py:534-541` | **Broken temporal metrics:** `ObjectTracker.update` creates synthetic `fn_{frame_idx}_{id(g)}` IDs for missed GTs, so tracked objects never record `False` flags (`consistency` always 1.0, `flicker_count` always 0). |
| 3 | **High** | `Main.py:348-365` | **Crash in video mode:** `FILTER_FOR_CLASS` references undefined `frame_list` when `frame_folder_mode` is `False`. |
| 4 | **High** | `Main.py:196, 581` | **Crash on polygons:** `_, cx, cy, bw, bh = raw_parts` raises `ValueError` on YOLO segmentation `.txt` files. |
| 5 | **High** | `Main.py:515, 540` vs `README.md:93,235` | **Silent data overwrite:** `README.md` promises Phase 1 is non-destructive, but `Main.py` calls `save_annotation()` on every frame during Phase 1 (and also auto-saves on erase/quit/navigation). |
| 6 | **High** | `Main.py:68-75` vs `eval_pipeline.py:114-125` | **Conflicting `COCO_TO_PROJECT_MAP`:** `Main.py` maps COCO `9→4` (Traffic Light), `19→5` (Cow); `eval_pipeline.py` maps `7→7` ("Truck→Traffic sign") and `4→4, 5→5, 6→6, 8→8, 9→9`. |
| 7 | **Medium** | `Main.py:369-374` | **Wasted VRAM (critical on 6 GB GPU):** Both `model_custom` and `model_base` are loaded to GPU unconditionally, even when `AUTO_ANNOTATE_WITH` is `1` or `2`. |
| 8 | **Medium** | `Main.py:631` | **HUD click bug:** Compares normalized window height `my_win / win_h` against `85 / frame_h` (mixing window & frame coordinates). |
| 9 | **Medium** | `Main.py:302-304` | **Aspect-ratio distortion:** `pygame.transform.scale` stretches frames to window size without letterboxing, causing cursor drift hacks (`SCALE_CORR_X/Y`, `OFFSET_X/Y`). |
| 10 | **Medium** | `Main.py:805, 815` | **UI freeze:** Pressing `G` calls blocking terminal `input()`, freezing the Pygame window. |
| 11 | **Medium** | `eval_pipeline.py:243-274` | **Class-agnostic IoU matching:** `match_predictions_to_gt` does not verify `pred['cls_id'] == gt['cls_id']` (misclassified overlapping boxes count as TP). |
| 12 | **Medium** | `fns.py:13, 25` | **Multi-dot filename bug:** `i.split('.')[0]` breaks on names like `cam.01.jpg`; `os.path.splitext` is needed. |
| 13 | **Medium** | `Main.py:380-381` | **YAML list crash:** Fails when `data.yaml` uses `names: [person, car, ...]` instead of a dict. |
| 14 | **Medium** | `Main.py:790` | **Division by zero:** `% len(ann_state.class_ids)` raises `ZeroDivisionError` if class list is empty. |
| 15 | **Low** | `Main.py:245-247` | **Label clipping:** Text background drawn at `y1 - 20` clips above the top edge when `y1 < 20`. |
| 16 | **Low** | `detection_core.py:43` | **Dead constant:** `MIN_SIGN_SIZE = 18` is defined but never enforced. |
| 17 | **Low** | `detection_core.py:135` | **JSON hazard:** `conf` remains `numpy.float32` instead of Python `float`. |
| 18 | **Low** | `README.md` | **Outdated docs:** Keybindings, Phase 1 behavior, OCR/TL status, and COCO-remap ordering do not match current code. |
