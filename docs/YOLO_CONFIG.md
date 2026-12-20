# YOLO Hyperparameter & Configuration System

## Architecture (`orangecv.training.yolo_schema` + `YoloConfigWidget`)

The YOLO configuration system separates parameter metadata from the PySide6 UI:

- **Operations**: `train`, `val`, `predict`, `export`.
- **Tasks**: `detect`, `segment`, `pose`, `obb`, `classify`.
- **8 UI Groups** (`QToolBox`):
  1. `Basic`
  2. `Model and Dataset`
  3. `Optimisation`
  4. `Augmentation`
  5. `Validation`
  6. `Hardware and Runtime`
  7. `Advanced`
  8. `Export/Deployment`

### Version Reconciliation & Transparency
- `EnvironmentService` extracts the installed Ultralytics `cfg/default.yaml` dictionary from the **selected** Python environment.
- `specs_for(operation, task, include_advanced=...)` filters parameters by operation, task, and Advanced mode toggle.
- `build_effective_args(cfg, installed_defaults=...)` compares configured keys against the installed Ultralytics defaults:
  - Supported keys are included in the final argument dictionary.
  - Unsupported keys (e.g. `crop_fraction`, `save_hybrid`, `optimize_for_mobile` in Ultralytics `8.4.48`) are **never silently dropped** — they are returned in `unsupported` and displayed to the user in the UI and **Inspect Effective Args** dialog.

### Configuration Management
- **Save / Load**: YAML and JSON serialization (`save_yolo_config`, `load_yolo_config`).
- **Duplicate / Reset**: Duplicate current config or reset to operation/task defaults.
- **Compare**: `diff_yolo_configs(cfg_a, cfg_b)` highlights parameter differences against any saved config file.
- **Execution**: `build_ultralytics_op_command(python_exe, cfg, installed_defaults=...)` builds the exact subprocess command for `train`, `val`, `predict`, or `export`.
