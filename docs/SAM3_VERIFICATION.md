# SAM 3 Backend Verification (Ultralytics 8.4.48)

> **Verification Method:** Read-only AST/source inspection of `ultralytics 8.4.48` installed in `/home/sachinm/codingalright/tridentwork/.venv`.  
> **Checkpoint Policy:** **No SAM 3 weights were downloaded or loaded.** KushakshaAI must NEVER auto-download SAM 3 checkpoints.

---

## 1. Verified Predictor Classes & Routing

Exports in `ultralytics.models.sam`:
- `SAM3Predictor` (interactive image segmentation)
- `SAM3SemanticPredictor` (open-vocabulary text + bbox/label image segmentation)
- `SAM3VideoPredictor` (video tracking & mask propagation; inherits `SAM2VideoPredictor` + `SAM3Predictor`)
- `SAM3VideoSemanticPredictor` (video text/semantic concept segmentation)

### Routing Rules Verified in `ultralytics.models.sam.SAM`
- `SAM.__init__(self, model="sam_b.pt")` requires a `.pt` or `.pth` extension (raises `NotImplementedError` otherwise).
- Sets `self.is_sam3 = "sam3" in Path(model).stem` — **the local checkpoint filename must contain `"sam3"`** for `SAM(...)` to route to `SAM3Predictor` and `build_interactive_sam3(...)`.
- `SAM.predict(source, stream=False, bboxes=None, points=None, labels=None, **kwargs)` overrides defaults to `conf=0.25, task="segment", mode="predict", imgsz=1024`.

### Model Builders Verified in `ultralytics.models.sam.build_sam3`
| Builder | Used By | Extra Runtime Requirement |
|---|---|---|
| `build_interactive_sam3(checkpoint_path, compile=None, with_backbone=True)` | `SAM3Predictor`, `SAM3VideoPredictor` | PyTorch + Ultralytics only (**does NOT require `clip`**) |
| `build_sam3_image_model(checkpoint_path, enable_segmentation=True, compile=False)` | `SAM3SemanticPredictor` | Calls `check_requirements("git+https://github.com/ultralytics/CLIP.git")` if `clip` is missing! (`clip` is **NOT** installed in `tridentwork/.venv`.) |

> **Critical Guard:** Before calling `SAM3SemanticPredictor`, our adapter MUST check `importlib.util.find_spec("clip")` and surface a clear installation prompt instead of letting Ultralytics run `pip install` silently in the background.

---

## 2. Supported Prompting Modes

| Mode | Predictor | Verified Parameters | Notes |
|---|---|---|---|
| **Interactive Points** (+ / −) | `SAM3Predictor` | `points=[[x, y], ...]`, `labels=[1, 0, ...]` | `1` = foreground, `0` = background |
| **Bounding Box Prompt** | `SAM3Predictor` / `SAM3SemanticPredictor` | `bboxes=[[x1, y1, x2, y2], ...]` | Refines existing manual or YOLO box into mask |
| **Text / Semantic Prompt** | `SAM3SemanticPredictor` | `inference(im, bboxes=..., labels=..., text=["..."])` | Requires `clip` package |
| **Video Propagation** | `SAM3VideoPredictor` | `propagate_in_video`, `add_new_prompts(obj_id, points/masks, frame_idx)` | Supports `clear_non_cond_mem` to bound memory |
| **Video Semantic** | `SAM3VideoSemanticPredictor` | `inference(im, bboxes=..., labels=..., text=...)`, `add_prompt`, `init_state` | Highest VRAM/compute demand |

*(Legacy `Main.py` / `cv2` arrays are BGR; Ultralytics SAM predictors document converting BGR NumPy arrays to RGB internally.)*

---

## 3. Checkpoint Requirements & Acquisition

- Checked `ultralytics/utils/downloads.py` in `8.4.48`: **zero built-in download URLs match `sam3`.**
- Therefore, users must acquire the official SAM 3 `.pt`/`.pth` checkpoint manually (per Meta's official SAM 3 release / license terms, e.g. gated Hugging Face access if applicable) and specify the local path in KushakshaAI settings.
- Naming rule: keep `"sam3"` in the filename stem (e.g., `sam3.pt`) so Ultralytics selects `SAM3Predictor`.
- Our `UltralyticsSAM3Backend` will assert `Path(checkpoint_path).is_file()` before invoking Ultralytics, ensuring zero unexpected network downloads.

---

## 4. Architecture & GPU Memory Assessment (6 GB RTX 3050 Laptop)

Verified architecture sizes in `build_sam3.py`:
- Vision Encoder (`ViT`): `img_size=1008`, `patch_size=14`, `embed_dim=1024`, `depth=32`, `num_heads=16`, `mlp_ratio=4.625` (plus `Sam3DualViTDetNeck`).
- Text Encoder (`VETextEncoder`, semantic model): `width=1024`, `heads=16`, `layers=24`, `d_model=256`.
- Fusion Encoder/Decoder: 6 encoder layers + 6 decoder layers (`num_queries=200`).
- Tracker Memory: 4-layer `MemoryAttention` + `MemoryEncoder` (`interpol_size=[1152, 1152]`).

**Practical Implication for 6144 MiB VRAM (unbenchmarked — no weights present):**
- Do **not** assume SAM 3 + YOLO + EasyOCR fit simultaneously in 6 GB VRAM.
- Exact peak VRAM **must be benchmarked** once the user supplies a local checkpoint.
- Required adapter safeguards:
  1. Lazy loading & explicit `unload()` via `ModelRegistry` (evict YOLO/OCR before loading SAM 3).
  2. Half precision (`half=True` / `fp16` where supported; verified in `predict.py` that `self.model.fp16 = self.args.half`).
  3. Enable `clear_non_cond_mem=True` for video propagation.
  4. Run all inference on a background worker thread (`QThreadPool`), never on the Qt UI thread.
  5. Catch `torch.cuda.OutOfMemoryError`, call `torch.cuda.empty_cache()`, and offer CPU fallback / clear user error message.

---

## 5. Modular Interface Design

`orangecv.core.types.SegmentationBackend` (already locked in Phase 0) decouples the Annotation Studio from Ultralytics SAM 3:
- `UltralyticsSAM3Backend` (future `orangecv.models.sam3_adapter`) is just one implementation.
- Alternative backends (e.g., SAM 2, FastSAM, MobileSAM, ONNX, or official Meta `sam3`) can be registered without modifying any PySide6 canvas or tool code.
