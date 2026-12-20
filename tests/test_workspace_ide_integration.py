# SPDX-License-Identifier: Apache-2.0

"""Tests for Home Workspace <-> Python IDE integration and workspace lifecycle."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from kushaksha_ide.core.settings import SettingsStore
from kushaksha_ide.modules.editor.editor_widget import PythonEditorWidget
from kushaksha_ide.ui.main_window import MainWindow


def test_workspace_persistence_and_restore(qtbot, tmp_path: Path) -> None:
    ws_dir = tmp_path / "proj_alpha"
    ws_dir.mkdir()
    (ws_dir / "main.py").write_text("print('alpha')\n", encoding="utf-8")

    settings_path = tmp_path / "settings.json"
    win1 = MainWindow(settings_store=SettingsStore(settings_path), enable_status_timer=False)
    qtbot.addWidget(win1)

    ws = win1.project_manager.create(ws_dir, name="AlphaProject")
    assert ws.root_path == ws_dir.resolve()
    assert "AlphaProject" in win1.workspace_pill.text()
    assert win1._home_widget is not None
    assert "AlphaProject" in win1._home_widget.current_ws_name_label.text()
    win1.close()

    # Re-open MainWindow -> restores last_workspace automatically
    win2 = MainWindow(settings_store=SettingsStore(settings_path), enable_status_timer=False)
    qtbot.addWidget(win2)
    assert win2.project_manager.current is not None
    assert win2.project_manager.current.root_path == ws_dir.resolve()
    assert "AlphaProject" in win2.workspace_pill.text()
    win2.close()


def test_invalid_workspace_path_handled_gracefully(qtbot, tmp_path: Path, monkeypatch) -> None:
    win = MainWindow(
        settings_store=SettingsStore(tmp_path / "settings.json"), enable_status_timer=False
    )
    qtbot.addWidget(win)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg) or QMessageBox.Ok
    )

    win.open_workspace(str(tmp_path / "does_not_exist"))
    assert len(warnings) == 1
    assert win.project_manager.current is None
    win.close()


def test_ide_explorer_tabs_edit_save_and_external_file(qtbot, tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws_one"
    (ws_dir / "pkg").mkdir(parents=True)
    py_file = ws_dir / "pkg" / "hello.py"
    py_file.write_text("x = 1\n", encoding="utf-8")
    md_file = ws_dir / "README.md"
    md_file.write_text("# Notes\n", encoding="utf-8")

    ext_file = tmp_path / "outside.txt"
    ext_file.write_text("external", encoding="utf-8")

    win = MainWindow(
        settings_store=SettingsStore(tmp_path / "settings.json"), enable_status_timer=False
    )
    qtbot.addWidget(win)
    win.project_manager.open(ws_dir)

    # Click "Open in Python IDE" from Home
    assert win._home_widget is not None
    win._home_widget.open_ide_btn.click()
    editor = win._editor_widget
    assert isinstance(editor, PythonEditorWidget)
    assert editor.workspace_root == ws_dir.resolve()
    assert not editor.file_tree.isHidden()
    assert editor.fs_model.rootPath() == str(ws_dir.resolve())
    assert ws_dir.name in editor.workspace_title_label.text()

    # Open multiple files in separate tabs (and avoid duplicating already-open file)
    ed_py = editor.open_file(py_file)
    ed_md = editor.open_file(md_file)
    assert ed_py is not None and ed_md is not None
    assert editor.open_file(py_file) is ed_py

    # Edit and save py_file -> writes to original path & clears dirty flag
    ed_py.selectAll()
    ed_py.insertPlainText("x = 42\n")
    assert ed_py.document().isModified() is True
    idx = editor.tabs.indexOf(ed_py)
    assert editor.tabs.tabText(idx).endswith("*")
    saved = editor.save_current()
    assert saved == py_file.resolve()
    assert py_file.read_text(encoding="utf-8") == "x = 42\n"
    assert ed_py.document().isModified() is False

    # Opening an external file does NOT change active workspace
    ed_ext = editor.open_file(ext_file)
    assert ed_ext is not None
    assert editor.workspace_root == ws_dir.resolve()
    assert win.project_manager.current is not None
    assert win.project_manager.current.root_path == ws_dir.resolve()
    win.close()


def test_workspace_switch_prompts_on_unsaved_and_updates_cwd(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    file_a = ws_a / "a.py"
    file_a.write_text("import os; print('CWD:', os.getcwd())\n", encoding="utf-8")
    file_b = ws_b / "b.py"
    file_b.write_text("import os; print('CWD_B:', os.getcwd())\n", encoding="utf-8")

    win = MainWindow(
        settings_store=SettingsStore(tmp_path / "settings.json"), enable_status_timer=False
    )
    qtbot.addWidget(win)
    win.open_workspace(str(ws_a))
    editor = win.navigate("editor")
    assert isinstance(editor, PythonEditorWidget)

    ed_a = editor.open_file(file_a)
    assert ed_a is not None
    ed_a.selectAll()
    ed_a.insertPlainText("# modified unsaved\n")
    assert editor.has_unsaved_changes() is True

    # 1. Cancel switch -> stays on ws_a with unsaved edits intact
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Cancel)
    win.open_workspace(str(ws_b))
    assert win.project_manager.current is not None
    assert win.project_manager.current.root_path == ws_a.resolve()
    assert editor.workspace_root == ws_a.resolve()
    assert editor.has_unsaved_changes() is True

    # 2. Discard switch -> moves to ws_b and updates explorer root
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Discard
    )
    win.open_workspace(str(ws_b))
    assert win.project_manager.current is not None
    assert win.project_manager.current.root_path == ws_b.resolve()
    assert editor.workspace_root == ws_b.resolve()
    assert editor.fs_model.rootPath() == str(ws_b.resolve())

    # 3. Verify script execution runs with working_dir == ws_b
    ed_b = editor.open_file(file_b)
    assert ed_b is not None
    editor.run_current()
    qtbot.waitUntil(lambda: not editor._runner.is_running, timeout=5000)
    assert f"CWD_B: {ws_b.resolve()}" in editor.console.toPlainText()
    win.close()
