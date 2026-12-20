# KushakshaAI — Audited Dependencies & Proposed Spec

> **Audit Note:** No packages were installed, upgraded, or removed during this audit. All versions below were read directly via read-only `importlib.metadata` inspection.

---

## 1. Audited Host Hardware & OS

| Component | Verified Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS (`noble`), x86_64 |
| Display Session | X11 (`XDG_SESSION_TYPE=x11`, `DISPLAY=:1`, no Wayland) |
| Qt System Lib | `libxcb-cursor0` **installed** (required by PySide6 on Ubuntu 24.04) |
| GPU | NVIDIA GeForce RTX 3050 **6GB Laptop GPU** (`6144 MiB` VRAM) |
| NVIDIA Driver / CUDA UMD | Driver `620.70.10` / CUDA UMD `13.5` |
| Disk Free (`/home/sachinm/codingalright/KushakshaAI`) | `389G` free / `937G` total (`57%` used) |
| Package Tooling | `uv 0.12.7` (`/home/sachinm/.local/bin/uv`) · no `conda` installed |

---

## 2. Audited Existing Python Environments

| Package | System Python (`/usr/bin/python3`) | `tridentwork/.venv` *(active annotator env)* | `tridentwork/dev_main/.venv` |
|---|---|---|---|
| **Python** | `3.12.3` | `3.12.3` | `3.12.3` |
| **PySide6** | *(missing)* | *(missing)* | *(missing)* |
| **PyQt5** | `5.15.10` | *(missing)* | `5.15.10` ⚠️ *(Qt5 conflict risk)* |
| **pygame** | *(missing)* | `2.6.1` | `2.6.1` |
| **opencv-python** | *(missing)* | `5.0.0.93` | `4.11.0.86` ⚠️ |
| **opencv-contrib-python** | *(missing)* | *(missing)* | `5.0.0.93` ⚠️ *(3 OpenCV wheels!)* |
| **opencv-python-headless** | *(missing)* | *(missing)* | `5.0.0.93` ⚠️ *(3 OpenCV wheels!)* |
| **numpy** | `1.26.4` | `2.5.4` | `2.2.6` |
| **torch** | *(missing)* | `2.11.0+cu128` (`CUDA: True`) | `2.11.0+cu128` (`CUDA: True`) |
| **torchvision** | *(missing)* | `0.26.0+cu128` | `0.26.0+cu128` |
| **torchaudio** | *(missing)* | `2.11.0+cu128` | *(missing)* |
| **nvidia-cuda-runtime-cu12** | *(missing)* | `12.8.90` | `12.8.90` |
| **nvidia-cudnn-cu12** | *(missing)* | `9.19.0.56` | `9.19.0.56` |
| **ultralytics** | *(missing)* | `8.4.48` *(incl. SAM 3 module)* | `8.4.117` |
| **easyocr** | *(missing)* | `1.7.2` | *(missing)* |
| **lap** | *(missing)* | `0.5.13` *(BoT-SORT helper)* | *(missing)* |
| **timm** | *(missing)* | `1.0.30` | `1.0.28` |
| **einops** | *(missing)* | *(missing)* | `0.8.2` |
| **PyYAML** | `6.0.1` | `6.0.3` | `6.0.2` |
| **pandas** | `2.1.4+dfsg` | `3.0.2` | `3.0.5` |
| **Pillow** | `10.2.0` | `12.3.0` | `12.3.0` |
| **scipy** | `1.11.4` | `1.17.1` | `1.15.3` |
| **matplotlib** | *(missing)* | `3.10.9` | `3.11.1` |
| **pytest** | `7.4.4` | *(missing)* | `7.4.4` |
| **sam2 / sam3 / transformers** | *(missing)* | *(missing)* *(built-in Ultralytics `sam3` exists)* | *(missing)* |
| **mypy / ruff / black** | *(missing)* | *(missing)* | *(missing)* |

### Other Virtualenvs Discovered (Not Inspected in Detail)
- `/home/sachinm/codingalright/tts_bot/.venv`
- `/home/sachinm/codingalright/genailearning/.venv`
- `/home/sachinm/codingalright/GateDB/venv`
- `/home/sachinm/codingalright/SE_work/.venv`
- `/home/sachinm/codingalright/SE_project/.venv`
- `/home/sachinm/codingalright/practice_Flask/.venv`
- `/home/sachinm/codingalright/roughwork/venv`

---

## 3. Legacy `gh_dist` Implicit Dependency Audit

`gh_dist` has **no `requirements.txt` or `pyproject.toml`**. Actual imports across its `.py` files:

| File | Third-Party Imports | Stdlib Imports |
|---|---|---|
| `Main.py` | `cv2`, `numpy`, `ultralytics`, `yaml` (`PyYAML`), `pygame` | `time`, `os`, `glob`, `shutil`, `collections.deque`, `threading.Thread` *(unused)* |
| `detection_core.py` | `cv2` *(unused currently)*, `numpy` *(unused currently)* (`easyocr` required in git history) | `threading.Thread` *(unused currently)* |
| `eval_pipeline.py` | `cv2`, `numpy`, `yaml` (`PyYAML`), `ultralytics`, `pandas` *(optional)* | `os`, `glob`, `argparse`, `json`, `csv`, `time`, `collections`, `datetime` |
| `fns.py` | *(none)* | `os`, `shutil`, `random` |
| `practice.py` | `cv2`, `numpy`, `ultralytics`, `easyocr`, `yaml` (`PyYAML`) | `time`, `os`, `glob`, `collections.deque`, `threading.Thread` |

> **Note:** `README.md` lists `opencv-python, ultralytics, easyocr, numpy, pyyaml` and omits `pygame` (added in `Main.py` later).

---

## 4. Ultralytics SAM 3 Capability Check (Verified in `tridentwork/.venv`)

Inspected `ultralytics 8.4.48` read-only:
- `ultralytics.models.sam` exports: `SAM`, `SAM2Predictor`, `SAM2DynamicInteractivePredictor`, `SAM2VideoPredictor`, **`SAM3Predictor`**, **`SAM3SemanticPredictor`**, **`SAM3VideoPredictor`**, **`SAM3VideoSemanticPredictor`**.
- Internal folder `ultralytics/models/sam/sam3/` contains `decoder.py`, `encoder.py`, `geometry_encoders.py`, `maskformer_segmentation.py`, `model_misc.py`, `necks.py`, `sam3_image.py`, `text_encoder_ve.py`, `vitdet.py`, `vl_combiner.py`.
- **No SAM 3 checkpoint weights** were found locally. Official SAM 3 model weights may require downloading from Hugging Face / gated source (not attempted during audit).

---

## 5. Proposed Dependency Groups (To Be Finalized in Stage 6)

> **Rule:** `KushakshaAI` must use its **own dedicated `uv` virtual environment** — do NOT install `PySide6` into `tridentwork/.venv` (which hosts legacy Pygame annotator) or `dev_main/.venv` (which has PyQt5 + 3 OpenCV wheels).

### 5.1 `orangecv` (Standalone — ZERO Qt / GUI Dependencies)

| Extra | Proposed Packages | Purpose |
|---|---|---|
| **core** (default) | `numpy>=1.26,<3`, `opencv-python-headless>=4.10`, `PyYAML>=6.0`, `Pillow>=10.0` | Headless image ops, codecs, geometry, dataset ops, pipeline core |
| `[yolo]` | `torch`, `torchvision`, `ultralytics>=8.4.0`, `lap>=0.5` | YOLO detect/seg inference, training config, BoT-SORT tracking |
| `[ocr]` | `easyocr>=1.7.0` | Restored `AsyncOCRProcessor` (uses local cache `/home/sachinm/codingalright/easyocr_models` if configured) |
| `[sam]` | `ultralytics>=8.4.0`, `torch` *(or optional standalone `sam3` / `transformers` once verified)* | SAM 3 promptable segmentation adapter |
| `[eval]` | `pandas>=2.1` *(optional — CSV stdlib fallback already exists)* | Rich tabular export & analysis |
| `[all]` | Union of `[yolo]`, `[ocr]`, `[sam]`, `[eval]` | Full CV backend |

### 5.2 `kushaksha-ide` (Desktop Application)

| Group | Proposed Packages | Purpose |
|---|---|---|
| **runtime** | `orangecv`, `PySide6>=6.7,<6.11`, `pyqtgraph>=0.13`, `psutil>=5.9`, `pygments>=2.17` | Qt6 desktop shell, fast plots, CPU/RAM monitoring, syntax highlighting *(zero DL deps)* |
| **optional `[metrics]`** | `nvidia-ml-py>=12.0` | Optional NVML-based NVIDIA Hardware Monitoring Dashboard (app degrades gracefully without it or without NVIDIA GPU) |
| **optional `[yolo]` / `[ocr]` / `[sam]` / `[eval]`** | Delegates to `orangecv[...]` | Strict per-workflow opt-in; never auto-installed or imported on startup |
| **dev** | `pytest>=8`, `pytest-qt>=4.4`, `ruff`, `mypy`, `types-PyYAML` | Automated testing, offscreen Qt testing, linting, typing |

### 5.2.1 Packaging Note on Independent YOLO vs SAM 3 (Scenarios C & D)
- `orangecv[sam]` currently references `ultralytics>=8.4.0` because Ultralytics bundles both YOLO and SAM 3 inside one wheel.
- **Runtime independence is still guaranteed:** installing `orangecv[sam]` does **not** load, initialize, or expose YOLO workflows unless the user enables them, and the `CapabilityRegistry` tracks `ultralytics` and `sam3` separately.
- A future alternative backend extra (e.g. standalone Meta `sam3` / ONNX) can fulfill `SegmentationBackend` without pulling `ultralytics` at all.

### 5.2.2 Capability Detection Rule (Zero-Import Probes)
- `CapabilityRegistry` MUST probe availability using `importlib.util.find_spec()`, `importlib.metadata.version()`, and `shutil.which()`.
- **Do NOT import `torch`, `ultralytics`, `easyocr`, `tensorrt`, or `pynvml` during app startup** solely to populate capability status — this avoids multi-second import lag and accidental CUDA context allocation.

### 5.3 Explicitly Excluded from `KushakshaAI` Environment
- `pygame` (replaced by PySide6 `QGraphicsView`/`QGraphicsScene`)
- `PyQt5` / `PyQt6` (conflicts with `PySide6`)
- `opencv-python` & `opencv-contrib-python` GUI wheels (keep **only** `opencv-python-headless` to prevent bundled `libqxcb.so` conflicts with PySide6 on X11!)

---

## 6. Known Version Conflicts & Verification Tasks for Stage 6

1. **Duplicate OpenCV wheels (`dev_main/.venv`):** Do not reuse that env as the IDE runtime; flag it as a warning in the Env Manager!
2. **OpenCV 5.0 vs 4.x:** `tridentwork/.venv` runs `opencv-python 5.0.0.93`. Verify all `orangecv` calls (`findContours`, `approxPolyDP`, `VideoCapture`, `VideoWriter`) in the new env; fall back to `opencv-python-headless>=4.10,<5` if any third-party dep (`easyocr`, `ultralytics`) hits ABI/API breaks.
3. **NumPy 2.x compatibility:** Test `easyocr 1.7.2` + `torch 2.11+cu128` + `ultralytics 8.4.x` + `pyqtgraph` together on the exact NumPy version resolved by `uv`.
4. **PySide6 + CUDA / `torch` dynamic library loading order:** Verify on Ubuntu 24.04 X11 whether importing `PySide6` before `torch` (or vice versa) causes any `libstdc++` / OpenGL / cuDNN conflicts.
5. **VRAM Budget (6144 MiB RTX 3050):** Document measured peak VRAM per model (custom YOLO, `yolo26l.pt`, EasyOCR GPU, SAM 3) during Stage 6 integration tests; enforce `ModelRegistry` lazy eviction defaults.
6. **ROS Jazzy `PYTHONPATH` Leakage:** This host exports `PYTHONPATH=/opt/ros/jazzy/...`, which auto-loads ROS `launch_testing` plugins into `pytest` and fails on missing `lark`. Run tests with `PYTHONPATH=""` and have the Env Manager strip/isolate foreign `PYTHONPATH` entries when launching managed subprocesses.

### 6.1 Phase 8 Subprocess Environment Inspection
- `EnvironmentService` (`src/kushaksha_ide/core/environment_service.py`) probes any user-selected Python interpreter in a `PYTHONPATH=""` subprocess using `importlib.metadata` and `importlib.util.find_spec()`, and reads Ultralytics' `cfg/default.yaml` from the **target** environment when present, without importing heavyweight ML libraries into the KushakshaAI GUI process.
