# Environment Manager & Dependency Synchronisation

## Authoritative Source of Truth: `EnvironmentService`

`kushaksha_ide.core.environment_service.EnvironmentService` is the single authoritative source of truth for the active Python interpreter across KushakshaAI.

### Tracked State (`EnvironmentInfo`)
- `interpreter`: Absolute path (preserving virtualenv symlinks via `os.path.abspath`, never `Path.resolve()` so `pyvenv.cfg` context is intact).
- `name` & `root`: Derived environment name and root directory.
- `python_version`: Probed from the target interpreter via subprocess (`PYTHONPATH=""`).
- `is_valid`: Whether the interpreter exists and executes cleanly.
- `packages`: Installed package versions (`dict[str, str]`) from `importlib.metadata` inside the **selected** interpreter.
- `module_specs`: Zero-import `importlib.util.find_spec(...)` checks for `cv2`, `orangecv`, `torch`, `ultralytics`, `ultralytics.models.sam.sam3`, `clip`, `easyocr`, `tensorrt`, `pynvml`.
- `ultralytics_schema`: Default configuration keys (`cfg/default.yaml`) and installed version extracted from the target interpreter when `ultralytics` is present.
- `cuda_runtime_available` & `import_errors`: Populated on explicit **"Verify Imports & CUDA"** action.

### Cross-Module Propagation
When the user switches environments in **Environment Manager** or **Settings**:
1. `EnvironmentService` probes the target interpreter asynchronously via `JobManager` (`QThreadPool`) with a `PYTHONPATH=""` sanitized environment (avoiding ROS Jazzy conflicts).
2. `environment_changed` signal updates:
   - `CapabilityRegistry` (re-evaluates `opencv`, `orangecv`, `pytorch`, `ultralytics`, `sam3`, `clip`, `easyocr`, `cuda`, `tensorrt`, `nvidia_monitoring`).
   - `MainWindow` status bar (`env_pill`).
   - All open modules implementing `refresh_capabilities()` (`HomeWidget`, `SettingsWidget`, `EnvironmentWidget`, `TrainingStudioWidget`, `InferenceLabWidget`, `SamPanelWidget`, `AnnotationStudioWidget`).
3. `SubprocessRunner` executes training, inference, Playground scripts, and Python IDE scripts using the active interpreter.
