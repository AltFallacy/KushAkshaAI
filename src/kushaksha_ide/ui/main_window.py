# SPDX-License-Identifier: Apache-2.0

"""Main KushakshaAI desktop window with sidebar navigation and lazy module host."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kushaksha_ide.modules.annotation.studio_widget import AnnotationStudioWidget

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.environment_service import EnvironmentService
from kushaksha_ide.core.hardware_monitor import HardwareMonitorService
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.core.settings import AppSettings, SettingsStore
from kushaksha_ide.core.workspace import ProjectManager
from kushaksha_ide.modules.hardware_monitor.dashboard_widget import HardwareDashboardWidget
from kushaksha_ide.modules.home.home_widget import HomeWidget
from kushaksha_ide.modules.settings.settings_widget import SettingsWidget
from kushaksha_ide.ui.command_palette import CommandEntry, CommandPaletteDialog
from kushaksha_ide.ui.module_host import ModuleDescriptor, ModuleHost
from kushaksha_ide.ui.theme import build_stylesheet

_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("home", "Home"),
    ("annotation", "Annotation Studio"),
    ("dataset", "Dataset Manager"),
    ("playground", "CV Playground"),
    ("editor", "Python IDE"),
    ("training", "Training Studio"),
    ("inference", "Inference Lab"),
    ("hardware_monitor", "Hardware Monitor"),
    ("env_manager", "Environments"),
    ("settings", "Settings"),
)


class MainWindow(QMainWindow):
    """Modular, lazy-loading PySide6 IDE shell for KushakshaAI."""

    def __init__(
        self,
        *,
        settings_store: SettingsStore | None = None,
        hardware_monitor: HardwareMonitorService | None = None,
        capability_registry: CapabilityRegistry | None = None,
        enable_status_timer: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("KushakshaAI — Computer Vision IDE")
        self.resize(1280, 780)
        self.setMinimumSize(900, 560)

        self.settings_store = settings_store or SettingsStore()
        self.settings: AppSettings = self.settings_store.load()
        self.job_manager = JobManager()
        self.env_service = EnvironmentService(
            self.job_manager, initial_interpreter=self.settings.active_python
        )
        self.project_manager = ProjectManager(self.settings_store, self.settings)
        self.capabilities = capability_registry or CapabilityRegistry(
            sam3_checkpoint_getter=lambda: self.settings.sam3_checkpoint_path,
            environment_service=self.env_service,
        )
        self.hardware_monitor = hardware_monitor or HardwareMonitorService(
            enable_gpu=self.settings.enable_gpu_monitoring
        )

        self._home_widget: HomeWidget | None = None
        self._hw_widget: HardwareDashboardWidget | None = None
        self._settings_widget: SettingsWidget | None = None
        self._annotation_widget: AnnotationStudioWidget | None = None
        self._editor_widget: Any = None
        self._ai_panel: Any = None
        self._training_widget: Any = None
        self._inference_widget: Any = None
        self._nav_buttons: dict[str, QPushButton] = {}
        self._commands: list[CommandEntry] = []

        self._build_ui()
        self._register_modules()
        self._register_commands()
        self._setup_shortcuts()
        self.apply_theme(self.settings.theme)

        self.env_service.environment_changed.connect(self._on_environment_changed)
        self.env_service.refresh_failed.connect(self._on_env_refresh_failed)
        self.project_manager.subscribe(lambda _ws: self._after_workspace_changed())
        self.project_manager.restore_last_workspace()

        self.navigate("home")
        self._update_status_bar()
        if enable_status_timer:
            QTimer.singleShot(150, lambda: self.env_service.refresh_active(async_mode=True))

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(max(1000, self.settings.hardware_poll_interval_ms))
        self._status_timer.timeout.connect(self._update_status_bar)
        if enable_status_timer:
            self._status_timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(210)
        sidebar.setMaximumWidth(260)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(12, 16, 12, 12)
        sb_layout.setSpacing(4)

        brand = QLabel("KUSHAKSHA AI")
        brand.setObjectName("BrandTitle")
        sb_layout.addWidget(brand)
        sub = QLabel("Computer Vision IDE")
        sub.setObjectName("BrandSubtitle")
        sb_layout.addWidget(sub)
        sb_layout.addSpacing(12)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        for key, label in _NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate(k))
            self._nav_group.addButton(btn)
            self._nav_buttons[key] = btn
            sb_layout.addWidget(btn)

        sb_layout.addStretch()
        palette_btn = QPushButton("Command Palette  (Ctrl+Shift+P)")
        palette_btn.clicked.connect(self.open_command_palette)
        sb_layout.addWidget(palette_btn)

        layout.addWidget(sidebar)

        # Lazy module host
        self.module_host = ModuleHost()
        layout.addWidget(self.module_host, stretch=1)

        # Status bar
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.workspace_pill = QLabel("Workspace: None")
        self.workspace_pill.setObjectName("StatusPill")
        self.env_pill = QLabel()
        self.env_pill.setObjectName("StatusPill")
        self.cap_pill = QLabel()
        self.cap_pill.setObjectName("StatusPill")
        self.resource_pill = QLabel("CPU — | RAM —")
        self.resource_pill.setObjectName("StatusPill")
        self.jobs_pill = QLabel("Jobs: 0")
        self.jobs_pill.setObjectName("StatusPill")

        status_bar.addWidget(self.workspace_pill)
        status_bar.addWidget(self.env_pill)
        status_bar.addPermanentWidget(self.cap_pill)
        status_bar.addPermanentWidget(self.resource_pill)
        status_bar.addPermanentWidget(self.jobs_pill)

    def _register_modules(self) -> None:
        def _make_home() -> QWidget:
            w = HomeWidget(
                self.project_manager,
                self.capabilities,
                environment_service=self.env_service,
                on_new_workspace=self.create_workspace_dialog,
                on_open_workspace=self.open_workspace_dialog,
                on_open_recent=self.open_workspace,
                on_close_workspace=self.close_workspace,
                on_navigate=self.navigate,
            )
            self._home_widget = w
            return w

        def _make_hw() -> QWidget:
            w = HardwareDashboardWidget(
                self.hardware_monitor,
                poll_interval_ms=self.settings.hardware_poll_interval_ms,
            )
            self._hw_widget = w
            return w

        def _make_settings() -> QWidget:
            w = SettingsWidget(self.settings, on_apply=self._on_settings_applied)
            self._settings_widget = w
            return w

        self.module_host.register(ModuleDescriptor("home", "Home", _make_home))

        def _make_annotation() -> QWidget:
            # Lazy import keeps startup fast and Annotation Studio decoupled
            from kushaksha_ide.modules.annotation.studio_widget import AnnotationStudioWidget

            def _make_ai_panel(studio: AnnotationStudioWidget) -> QWidget:
                from kushaksha_ide.modules.annotation.ai_assist_panel import AIAssistPanel

                panel = AIAssistPanel(
                    self.capabilities,
                    self.job_manager,
                    get_current_image=studio.current_image,
                    get_existing_records=studio.current_records,
                    get_active_class_id=studio.class_manager.active_class_id,
                    sam3_checkpoint_path=self.settings.sam3_checkpoint_path,
                    vram_warning_fn=self.hardware_monitor.estimate_vram_warning,
                    on_open_settings=lambda: self.navigate("settings"),
                )
                panel.records_ready.connect(studio.apply_ai_records)
                self._ai_panel = panel
                return panel

            w = AnnotationStudioWidget(
                save_policy=self.settings.save_policy(),
                ai_panel_factory=_make_ai_panel,
            )
            self._annotation_widget = w
            return w

        self.module_host.register(
            ModuleDescriptor("annotation", "Annotation Studio", _make_annotation)
        )

        def _make_dataset() -> QWidget:
            from kushaksha_ide.modules.dataset_manager.dataset_widget import DatasetManagerWidget

            return DatasetManagerWidget(self.job_manager)

        self.module_host.register(ModuleDescriptor("dataset", "Dataset Manager", _make_dataset))

        def _make_playground() -> QWidget:
            from kushaksha_ide.modules.playground.playground_widget import PlaygroundWidget

            w = PlaygroundWidget()
            w.export_code_requested.connect(self._export_code_to_editor)
            return w

        self.module_host.register(ModuleDescriptor("playground", "CV Playground", _make_playground))

        def _make_editor() -> QWidget:
            from kushaksha_ide.modules.editor.editor_widget import PythonEditorWidget

            w = PythonEditorWidget(
                get_python_exe=lambda: self.env_service.active_interpreter,
                project_manager=self.project_manager,
            )
            self._editor_widget = w
            return w

        self.module_host.register(ModuleDescriptor("editor", "Python IDE", _make_editor))

        def _make_training() -> QWidget:
            from kushaksha_ide.modules.training.training_widget import TrainingStudioWidget

            w = TrainingStudioWidget(
                self.capabilities,
                self.hardware_monitor,
                get_python_exe=lambda: self.env_service.active_interpreter,
                environment_service=self.env_service,
                on_open_settings=lambda: self.navigate("settings"),
            )
            self._training_widget = w
            return w

        self.module_host.register(ModuleDescriptor("training", "Training Studio", _make_training))

        def _make_inference() -> QWidget:
            from kushaksha_ide.modules.inference_lab.lab_widget import InferenceLabWidget

            w = InferenceLabWidget(
                self.capabilities,
                self.job_manager,
                environment_service=self.env_service,
                on_open_settings=lambda: self.navigate("settings"),
            )
            w.open_frame_requested.connect(self._open_frame_in_annotation)
            self._inference_widget = w
            return w
            return w

        self.module_host.register(ModuleDescriptor("inference", "Inference Lab", _make_inference))

        def _make_env() -> QWidget:
            from kushaksha_ide.modules.env_manager.env_widget import EnvManagerWidget

            def _apply_interp(path: str) -> None:
                self.settings.active_python = path
                self.settings_store.save(self.settings)
                self._update_status_bar()

            return EnvManagerWidget(
                self.job_manager,
                environment_service=self.env_service,
                active_python=self.settings.active_python,
                on_select_python=_apply_interp,
            )

        self.module_host.register(
            ModuleDescriptor("hardware_monitor", "Hardware Monitor", _make_hw)
        )
        self.module_host.register(ModuleDescriptor("env_manager", "Environments", _make_env))
        self.module_host.register(ModuleDescriptor("settings", "Settings", _make_settings))

    def _register_commands(self) -> None:
        self._commands = [
            CommandEntry(
                key=f"nav:{key}",
                title=f"Go to {label}",
                category="Navigation",
                handler=lambda k=key: self.navigate(k),  # type: ignore[misc]
            )
            for key, label in _NAV_ITEMS
        ] + [
            CommandEntry("ws:new", "New Workspace", "Workspace", self.create_workspace_dialog),
            CommandEntry("ws:open", "Open Workspace", "Workspace", self.open_workspace_dialog),
            CommandEntry(
                "theme:toggle", "Toggle Dark / Light Theme", "Appearance", self.toggle_theme
            ),
        ]

    def _setup_shortcuts(self) -> None:
        palette_action = QAction("Command Palette", self)
        palette_action.setShortcut(QKeySequence("Ctrl+Shift+P"))
        palette_action.triggered.connect(self.open_command_palette)
        self.addAction(palette_action)

    def navigate(self, key: str) -> QWidget:
        was_instantiated = self.module_host.is_instantiated(key)
        widget = self.module_host.activate(key)
        if not was_instantiated and hasattr(widget, "set_workspace"):
            widget.set_workspace(self.project_manager.current)
        btn = self._nav_buttons.get(key)
        if btn is not None:
            btn.setChecked(True)
        return widget

    def apply_theme(self, theme_name: str) -> None:
        self.setStyleSheet(build_stylesheet(theme_name))

    def toggle_theme(self) -> None:
        self.settings.theme = "light" if self.settings.theme == "dark" else "dark"
        self.settings_store.save(self.settings)
        self.apply_theme(self.settings.theme)

    def open_command_palette(self) -> None:
        dialog = CommandPaletteDialog(self._commands, self)
        if dialog.exec() == CommandPaletteDialog.DialogCode.Accepted:
            cmd = dialog.selected_command()
            if cmd is not None:
                cmd.handler()

    def _confirm_workspace_switch(self, action_label: str = "switching workspaces") -> bool:
        if self._editor_widget is None:
            return True
        return bool(self._editor_widget.confirm_discard_or_save_before_switch(action_label))

    def create_workspace_dialog(self) -> None:
        if not self._confirm_workspace_switch("creating a new workspace"):
            return
        directory = QFileDialog.getExistingDirectory(self, "Select Folder for New Workspace")
        if not directory:
            return
        try:
            self.project_manager.create(directory, python_interpreter=self.settings.active_python)
        except OSError as exc:
            QMessageBox.warning(self, "Workspace Error", f"Could not create workspace:\n{exc}")
            return

    def open_workspace_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open Workspace Folder")
        if not directory:
            return
        self.open_workspace(directory)

    def open_workspace(self, path: str) -> None:
        if not self._confirm_workspace_switch("switching workspaces"):
            return
        try:
            self.project_manager.open(path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "Workspace Error", f"Could not open workspace:\n{exc}")
            return

    def close_workspace(self) -> None:
        if not self._confirm_workspace_switch("closing the workspace"):
            return
        self.project_manager.close()

    def _after_workspace_changed(self) -> None:
        ws = self.project_manager.current
        if self._home_widget is not None:
            self._home_widget.refresh_workspace()
            self._home_widget.refresh_recent()
        for w in self.module_host.loaded_widgets():
            if hasattr(w, "set_workspace"):
                w.set_workspace(ws)
        self._update_status_bar()

    def _export_code_to_editor(self, title: str, code: str) -> None:
        from kushaksha_ide.modules.editor.editor_widget import PythonEditorWidget

        editor = self.navigate("editor")
        if isinstance(editor, PythonEditorWidget):
            editor.open_code_in_new_tab(title, code)

    def _open_frame_in_annotation(self, media_path: str, frame_idx: int) -> None:
        from orangecv.media.sources import is_frame_folder

        from kushaksha_ide.modules.annotation.studio_widget import AnnotationStudioWidget

        studio = self.navigate("annotation")
        if isinstance(studio, AnnotationStudioWidget):
            if is_frame_folder(media_path):
                studio.open_image_folder(media_path)
            else:
                studio.open_video(media_path)
            studio.goto_visible_index(frame_idx, fit=True)

    def _on_settings_applied(self, settings: AppSettings) -> None:
        self.settings_store.save(settings)
        self.apply_theme(settings.theme)
        self.hardware_monitor.set_gpu_enabled(settings.enable_gpu_monitoring)
        self._status_timer.setInterval(max(1000, settings.hardware_poll_interval_ms))
        if self._hw_widget is not None:
            self._hw_widget.set_poll_interval(settings.hardware_poll_interval_ms)
        if self._annotation_widget is not None:
            self._annotation_widget.set_save_policy(settings.save_policy())
        if settings.active_python != self.env_service.active_interpreter:
            self.env_service.set_active_interpreter_async(
                settings.active_python, force_refresh=True
            )
        else:
            self.capabilities.refresh()
            self._sync_capability_views()
        self._update_status_bar()

    def _on_environment_changed(self, info: Any) -> None:
        self.settings.active_python = info.interpreter
        self.settings_store.save(self.settings)
        self.capabilities.refresh()
        if self._settings_widget is not None:
            self._settings_widget.sync_from_settings(self.settings)
        self._sync_capability_views()
        self._update_status_bar()

    def _on_env_refresh_failed(self, message: str) -> None:
        self.statusBar().showMessage(f"Environment error: {message}", 5000)

    def _sync_capability_views(self) -> None:
        if self._home_widget is not None:
            self._home_widget.refresh_capabilities(force=False)
        if self._training_widget is not None:
            self._training_widget.refresh_capabilities()
        if self._inference_widget is not None:
            self._inference_widget.refresh_capabilities()
        if self._ai_panel is not None:
            self._ai_panel.refresh_capabilities()

    def _update_status_bar(self) -> None:
        ws = self.project_manager.current
        self.workspace_pill.setText(f"Workspace: {ws.name}" if ws else "Workspace: None")
        info = self.env_service.active_info
        env_text = (
            f"Env: {info.name} ({info.python_version})"
            if info.is_valid
            else f"Env: {info.name} (INVALID)"
        )
        self.env_pill.setText(env_text)
        avail, total = self.capabilities.summary_counts()
        self.cap_pill.setText(f"Capabilities: {avail}/{total}")
        self.jobs_pill.setText(f"Jobs: {self.job_manager.active_count}")

        # Avoid initializing NVML from the passive status bar on startup
        if self._hw_widget is not None or self.hardware_monitor.nvml_active:
            snap = self.hardware_monitor.snapshot()
            res = f"CPU {snap.cpu_percent:.0f}% | RAM {snap.ram_percent:.0f}%"
            if snap.nvml_available and snap.gpus:
                g = snap.gpus[0]
                res += f" | VRAM {g.used_vram_mb:.0f}/{g.total_vram_mb:.0f} MiB"
            self.resource_pill.setText(res)
        else:
            self.resource_pill.setText("Hardware: Open monitor to poll")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if (
            self._editor_widget is not None
            and not self._editor_widget.confirm_discard_or_save_before_switch(
                action_label="closing KushakshaAI"
            )
        ):
            event.ignore()
            return
        if (
            self._annotation_widget is not None
            and not self._annotation_widget.confirm_discard_or_save(
                action_label="closing KushakshaAI"
            )
        ):
            event.ignore()
            return
        if self._annotation_widget is not None:
            self._annotation_widget.close_media()
        self._status_timer.stop()
        if self._hw_widget is not None:
            self._hw_widget.stop_polling()
        self.job_manager.cancel_all()
        self.job_manager.wait_for_done(2000)
        self.hardware_monitor.shutdown()
        super().closeEvent(event)

    @property
    def status_flags(self) -> Qt.WindowType:
        return self.windowFlags()
