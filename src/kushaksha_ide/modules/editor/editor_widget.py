# SPDX-License-Identifier: Apache-2.0

"""Multi-tab Python & project code editor with workspace file explorer and runner."""

from __future__ import annotations

import keyword
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QDir, QModelIndex, QRect, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFileSystemModel,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.jobs import SubprocessRunner
from kushaksha_ide.core.workspace import ProjectManager, ProjectWorkspace


class PythonSyntaxHighlighter(QSyntaxHighlighter):
    """Lightweight Python syntax highlighter using orange/dark-friendly colors."""

    def __init__(self, document: QTextDocument) -> None:
        super().__init__(document)
        self._rules: list[tuple[re.Pattern[str], QTextCharFormat]] = []

        kw_fmt = QTextCharFormat()
        kw_fmt.setForeground(QColor("#FF6B1A"))
        kw_fmt.setFontWeight(QFont.Weight.Bold)
        for kw in keyword.kwlist:
            self._rules.append((re.compile(rf"\b{kw}\b"), kw_fmt))

        str_fmt = QTextCharFormat()
        str_fmt.setForeground(QColor("#98C379"))
        self._rules.append((re.compile(r"'[^'\\]*(\\.[^'\\]*)*'"), str_fmt))
        self._rules.append((re.compile(r'"[^"\\]*(\\.[^"\\]*)*"'), str_fmt))

        num_fmt = QTextCharFormat()
        num_fmt.setForeground(QColor("#E5C07B"))
        self._rules.append((re.compile(r"\b\d+(\.\d+)?\b"), num_fmt))

        cmt_fmt = QTextCharFormat()
        cmt_fmt.setForeground(QColor("#737B8C"))
        cmt_fmt.setFontItalic(True)
        self._rules.append((re.compile(r"#[^\n]*"), cmt_fmt))

    def highlightBlock(self, text: str) -> None:
        for pattern, fmt in self._rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), fmt)


class _LineNumberArea(QWidget):
    def __init__(self, editor: CodeTextEdit) -> None:
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        self._editor.paint_line_numbers(event)


class CodeTextEdit(QPlainTextEdit):
    """QPlainTextEdit with line-number gutter and optional Python syntax highlighting."""

    def __init__(
        self,
        *,
        enable_python_highlight: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        font = QFont("JetBrains Mono, Consolas, Ubuntu Mono, monospace")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(11)
        self.setFont(font)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)

        self._highlighter: PythonSyntaxHighlighter | None = (
            PythonSyntaxHighlighter(self.document()) if enable_python_highlight else None
        )
        self._line_area = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_margins)
        self.updateRequest.connect(self._update_line_area)
        self._update_margins(0)

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 12 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_margins(self, _count: int) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_margins(0)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_area.setGeometry(
            QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height())
        )

    def paint_line_numbers(self, event) -> None:
        painter = QPainter(self._line_area)
        painter.fillRect(event.rect(), QColor("#101216"))
        block = self.firstVisibleBlock()
        block_num = block.blockNumber()
        top = int(round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top()))
        bottom = top + int(round(self.blockBoundingRect(block).height()))
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(QColor("#737B8C"))
                painter.drawText(
                    0,
                    top,
                    self._line_area.width() - 4,
                    self.fontMetrics().height(),
                    Qt.AlignmentFlag.AlignRight,
                    str(block_num + 1),
                )
            block = block.next()
            top = bottom
            bottom = top + int(round(self.blockBoundingRect(block).height()))
            block_num += 1


class PythonEditorWidget(QWidget):
    """Tabbed Python & project IDE with workspace file explorer and script runner."""

    def __init__(
        self,
        *,
        get_python_exe: Callable[[], str] | None = None,
        project_manager: ProjectManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_python = get_python_exe or (lambda: sys.executable)
        self._projects = project_manager
        self._workspace_root: Path | None = None
        self._tab_paths: dict[QWidget, Path | None] = {}
        self._tab_titles: dict[QWidget, str] = {}
        self._runner = SubprocessRunner(self)
        self._runner.stdout_received.connect(self._append_console)
        self._runner.stderr_received.connect(self._append_console)
        self._runner.finished.connect(self._on_run_finished)
        self._runner.error_occurred.connect(lambda err: self._append_console(f"\n[ERROR] {err}\n"))

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        bar = QHBoxLayout()
        new_btn = QPushButton("New")
        new_btn.clicked.connect(lambda: self.new_tab())
        open_btn = QPushButton("Open...")
        open_btn.clicked.connect(self._open_file_dialog)
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self.save_current)
        save_all_btn = QPushButton("Save All")
        save_all_btn.clicked.connect(self.save_all)
        self.run_btn = QPushButton("Run")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_current)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._runner.terminate)
        self.console: QPlainTextEdit
        clear_btn = QPushButton("Clear Output")
        clear_btn.clicked.connect(lambda: self.console.clear())
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("MutedLabel")

        for btn in (
            new_btn,
            open_btn,
            save_btn,
            save_all_btn,
            self.run_btn,
            self.stop_btn,
            clear_btn,
        ):
            bar.addWidget(btn)
        bar.addStretch()
        bar.addWidget(self.status_label)
        root.addLayout(bar)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Workspace File Explorer
        explorer_card = QFrame()
        explorer_card.setObjectName("Card")
        exp_layout = QVBoxLayout(explorer_card)
        exp_layout.setContentsMargins(10, 10, 10, 10)
        exp_layout.setSpacing(6)

        self.workspace_title_label = QLabel("Workspace: None")
        self.workspace_title_label.setObjectName("SectionTitle")
        self.workspace_path_label = QLabel("Open a workspace from Home to browse project files.")
        self.workspace_path_label.setObjectName("MutedLabel")
        self.workspace_path_label.setWordWrap(True)
        exp_layout.addWidget(self.workspace_title_label)
        exp_layout.addWidget(self.workspace_path_label)

        exp_bar = QHBoxLayout()
        exp_bar.setSpacing(4)
        self.refresh_tree_btn = QPushButton("Refresh")
        self.refresh_tree_btn.clicked.connect(self.refresh_explorer)
        self.new_file_btn = QPushButton("+File")
        self.new_file_btn.clicked.connect(self._create_new_file)
        self.new_dir_btn = QPushButton("+Dir")
        self.new_dir_btn.clicked.connect(self._create_new_folder)
        self.rename_btn = QPushButton("Rename")
        self.rename_btn.clicked.connect(self._rename_selected)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._delete_selected)
        for btn in (
            self.refresh_tree_btn,
            self.new_file_btn,
            self.new_dir_btn,
            self.rename_btn,
            self.delete_btn,
        ):
            exp_bar.addWidget(btn)
        exp_layout.addLayout(exp_bar)

        self.fs_model = QFileSystemModel(self)
        self.fs_model.setFilter(QDir.Filter.AllEntries | QDir.Filter.NoDotAndDotDot)
        self.file_tree = QTreeView()
        self.file_tree.setModel(self.fs_model)
        self.file_tree.setHeaderHidden(True)
        for col in (1, 2, 3):
            self.file_tree.hideColumn(col)
        self.file_tree.doubleClicked.connect(self._on_tree_activated)
        self.file_tree.activated.connect(self._on_tree_activated)
        exp_layout.addWidget(self.file_tree, stretch=1)

        self.explorer_empty_label = QLabel(
            "No active workspace.\nUse Home -> New Workspace or Open Workspace."
        )
        self.explorer_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.explorer_empty_label.setObjectName("MutedLabel")
        self.explorer_empty_label.setWordWrap(True)
        exp_layout.addWidget(self.explorer_empty_label)

        main_splitter.addWidget(explorer_card)

        # Right: Editor Tabs + Console
        editor_splitter = QSplitter(Qt.Orientation.Vertical)
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        editor_splitter.addWidget(self.tabs)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setPlaceholderText("Script stdout / stderr...")
        editor_splitter.addWidget(self.console)
        editor_splitter.setStretchFactor(0, 3)
        editor_splitter.setStretchFactor(1, 1)

        main_splitter.addWidget(editor_splitter)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 3)
        main_splitter.setSizes([250, 720])
        root.addWidget(main_splitter, stretch=1)

        self.new_tab(
            title="untitled.py",
            code="import orangecv as ocv\n\nprint('OrangeCV version:', ocv.__version__)\n",
        )
        if self._projects is not None:
            self.set_workspace(self._projects.current)
        else:
            self.set_workspace(None)

    # ------------------------------------------------------------------
    # Workspace & File Explorer
    # ------------------------------------------------------------------

    @property
    def workspace_root(self) -> Path | None:
        return self._workspace_root

    def set_workspace(self, workspace: ProjectWorkspace | None) -> None:
        """Bind the file explorer and script working directory to the active workspace."""
        prev_root = self._workspace_root
        new_root = workspace.root_path if workspace is not None else None
        self._workspace_root = new_root

        if workspace is None or new_root is None:
            self.workspace_title_label.setText("Workspace: None")
            self.workspace_path_label.setText(
                "No workspace is open. Open or create a workspace from Home."
            )
            self.file_tree.setVisible(False)
            self.explorer_empty_label.setVisible(True)
            for btn in (
                self.refresh_tree_btn,
                self.new_file_btn,
                self.new_dir_btn,
                self.rename_btn,
                self.delete_btn,
            ):
                btn.setEnabled(False)
        else:
            self.workspace_title_label.setText(f"Workspace: {workspace.name}")
            self.workspace_path_label.setText(str(new_root))
            self.explorer_empty_label.setVisible(False)
            self.file_tree.setVisible(True)
            for btn in (
                self.refresh_tree_btn,
                self.new_file_btn,
                self.new_dir_btn,
                self.rename_btn,
                self.delete_btn,
            ):
                btn.setEnabled(True)
            self.refresh_explorer()

        # Close unmodified tabs from a previous workspace when switching
        if prev_root != new_root:
            for idx in range(self.tabs.count() - 1, -1, -1):
                w = self.tabs.widget(idx)
                if not isinstance(w, CodeTextEdit):
                    continue
                if w.document().isModified():
                    continue
                p = self._tab_paths.get(w)
                if p is None or new_root is None or not self._is_under(p, new_root):
                    self._tab_paths.pop(w, None)
                    self._tab_titles.pop(w, None)
                    self.tabs.removeTab(idx)
                    w.deleteLater()
            if self.tabs.count() == 0:
                self.new_tab(title="untitled.py", code="")

    @staticmethod
    def _is_under(path: Path, parent: Path) -> bool:
        try:
            path.resolve().relative_to(parent.resolve())
            return True
        except ValueError:
            return False

    def refresh_explorer(self) -> None:
        if self._workspace_root is None or not self._workspace_root.is_dir():
            return
        root_str = str(self._workspace_root)
        # Re-setting root path forces QFileSystemModel to re-scan cleanly
        self.fs_model.setRootPath("")
        idx = self.fs_model.setRootPath(root_str)
        self.file_tree.setRootIndex(idx)

    def _selected_explorer_dir(self) -> Path | None:
        if self._workspace_root is None:
            return None
        idx = self.file_tree.currentIndex()
        if not idx.isValid():
            return self._workspace_root
        p = Path(self.fs_model.filePath(idx))
        return p if p.is_dir() else p.parent

    def _on_tree_activated(self, index: QModelIndex) -> None:
        if not index.isValid():
            return
        p = Path(self.fs_model.filePath(index))
        if p.is_file():
            self.open_file(p)

    def _create_new_file(self) -> None:
        base = self._selected_explorer_dir()
        if base is None:
            return
        name, ok = QInputDialog.getText(self, "New File", "File name (e.g. train_eval.py):")
        if not ok or not name.strip():
            return
        target = base / name.strip()
        if target.exists():
            QMessageBox.warning(self, "File Exists", f"{target.name} already exists.")
            return
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("", encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Create Failed", str(exc))
            return
        self.refresh_explorer()
        self.open_file(target)

    def _create_new_folder(self) -> None:
        base = self._selected_explorer_dir()
        if base is None:
            return
        name, ok = QInputDialog.getText(self, "New Folder", "Folder name:")
        if not ok or not name.strip():
            return
        target = base / name.strip()
        try:
            target.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            QMessageBox.warning(self, "Create Folder Failed", str(exc))
            return
        self.refresh_explorer()

    def _rename_selected(self) -> None:
        idx = self.file_tree.currentIndex()
        if not idx.isValid():
            return
        src = Path(self.fs_model.filePath(idx))
        if self._workspace_root is not None and src.resolve() == self._workspace_root.resolve():
            return
        new_name, ok = QInputDialog.getText(self, "Rename", "New name:", text=src.name)
        if not ok or not new_name.strip() or new_name.strip() == src.name:
            return
        dst = src.parent / new_name.strip()
        if dst.exists():
            QMessageBox.warning(self, "Rename Failed", f"{dst.name} already exists.")
            return
        try:
            src.rename(dst)
        except OSError as exc:
            QMessageBox.warning(self, "Rename Failed", str(exc))
            return
        # Update any open tab tracking the renamed file
        for w, path in list(self._tab_paths.items()):
            if path is not None and path.resolve() == src.resolve():
                self._tab_paths[w] = dst
                self._tab_titles[w] = dst.name
                self._refresh_tab_title(w)
        self.refresh_explorer()

    def _delete_selected(self) -> None:
        idx = self.file_tree.currentIndex()
        if not idx.isValid():
            return
        target = Path(self.fs_model.filePath(idx))
        if self._workspace_root is not None and target.resolve() == self._workspace_root.resolve():
            return
        kind = "folder and all its contents" if target.is_dir() else "file"
        ans = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Permanently delete {kind} '{target.name}'?",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            QMessageBox.warning(self, "Delete Failed", str(exc))
            return
        for tab_idx in range(self.tabs.count() - 1, -1, -1):
            w = self.tabs.widget(tab_idx)
            if w is None:
                continue
            p = self._tab_paths.get(w)
            if p is not None and (p == target or (target.is_dir() and self._is_under(p, target))):
                self._tab_paths.pop(w, None)
                self._tab_titles.pop(w, None)
                self.tabs.removeTab(tab_idx)
                w.deleteLater()
        self.refresh_explorer()

    # ------------------------------------------------------------------
    # Tabs, Open, Save, Unsaved Prompts
    # ------------------------------------------------------------------

    def new_tab(
        self,
        *,
        title: str = "untitled.py",
        code: str = "",
        path: Path | None = None,
    ) -> CodeTextEdit:
        is_python = path is None or path.suffix.lower() == ".py"
        ed = CodeTextEdit(enable_python_highlight=is_python)
        ed.setPlainText(code)
        ed.document().setModified(False)
        idx = self.tabs.addTab(ed, title)
        self._tab_paths[ed] = path
        self._tab_titles[ed] = title
        ed.document().modificationChanged.connect(lambda _m, w=ed: self._refresh_tab_title(w))
        self.tabs.setCurrentIndex(idx)
        return ed

    def _refresh_tab_title(self, editor: QWidget) -> None:
        idx = self.tabs.indexOf(editor)
        if idx < 0 or not isinstance(editor, CodeTextEdit):
            return
        base = self._tab_titles.get(editor, "untitled.py")
        suffix = "*" if editor.document().isModified() else ""
        self.tabs.setTabText(idx, f"{base}{suffix}")

    def open_code_in_new_tab(self, title: str, code: str) -> CodeTextEdit:
        return self.new_tab(title=title, code=code, path=None)

    def open_file(self, path: str | Path) -> CodeTextEdit | None:
        """Open a file by filesystem path in a tab (focusing if already open)."""
        p = Path(path).expanduser().resolve()
        for idx in range(self.tabs.count()):
            w = self.tabs.widget(idx)
            if w is None:
                continue
            existing = self._tab_paths.get(w)
            if existing is not None and existing.resolve() == p and isinstance(w, CodeTextEdit):
                self.tabs.setCurrentIndex(idx)
                return w
        try:
            content = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            QMessageBox.warning(self, "Open Failed", f"Could not open {p.name}:\n{exc}")
            return None
        ed = self.new_tab(title=p.name, code=content, path=p)
        self.status_label.setText(f"Opened {p.name}")
        return ed

    def current_editor(self) -> CodeTextEdit | None:
        w = self.tabs.currentWidget()
        return w if isinstance(w, CodeTextEdit) else None

    def _open_file_dialog(self) -> None:
        start_dir = str(self._workspace_root) if self._workspace_root is not None else ""
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            start_dir,
            (
                "Project & Text Files "
                "(*.py *.json *.yaml *.yml *.toml *.md *.txt *.cfg *.ini *.sh);;All Files (*)"
            ),
        )
        if not path_str:
            return
        self.open_file(path_str)

    def has_unsaved_changes(self) -> bool:
        return any(
            isinstance(w, CodeTextEdit) and w.document().isModified() for w in self._tab_paths
        )

    def _save_editor(self, ed: CodeTextEdit) -> Path | None:
        path = self._tab_paths.get(ed)
        if path is None:
            start_dir = (
                str(self._workspace_root / "script.py")
                if self._workspace_root is not None
                else "script.py"
            )
            out, _ = QFileDialog.getSaveFileName(
                self,
                "Save File",
                start_dir,
                (
                    "Python (*.py);;"
                    "Text & Config (*.json *.yaml *.yml *.toml *.md *.txt);;All Files (*)"
                ),
            )
            if not out:
                return None
            path = Path(out)
        path.write_text(ed.toPlainText(), encoding="utf-8")
        ed.document().setModified(False)
        self._tab_paths[ed] = path
        self._tab_titles[ed] = path.name
        self._refresh_tab_title(ed)
        self.status_label.setText(f"Saved {path.name}")
        if self._workspace_root is not None and self._is_under(path, self._workspace_root):
            self.refresh_explorer()
        return path

    def save_current(self) -> Path | None:
        ed = self.current_editor()
        if ed is None:
            return None
        return self._save_editor(ed)

    def save_all(self) -> bool:
        for w in list(self._tab_paths):
            if (
                isinstance(w, CodeTextEdit)
                and w.document().isModified()
                and self._save_editor(w) is None
            ):
                return False
        return True

    def confirm_discard_or_save_before_switch(
        self, action_label: str = "switching workspaces"
    ) -> bool:
        """Prompt Save / Discard / Cancel when modified tabs exist; False cancels."""
        if not self.has_unsaved_changes():
            return True
        ans = QMessageBox.question(
            self,
            "Unsaved Editor Changes",
            f"You have unsaved file changes in the Python IDE. Save them before {action_label}?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if ans == QMessageBox.StandardButton.Save:
            return self.save_all()
        return ans == QMessageBox.StandardButton.Discard

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_current(self) -> None:
        ed = self.current_editor()
        if ed is None or self._runner.is_running:
            return
        exe = self._get_python().strip() or sys.executable
        path = self._tab_paths.get(ed)
        self.console.clear()
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText(f"Running with {Path(exe).name}...")
        cwd = (
            str(self._workspace_root)
            if self._workspace_root is not None
            else (str(path.parent) if path is not None else None)
        )
        if path is not None:
            if ed.document().isModified():
                self._save_editor(ed)
            self._runner.start(exe, [str(path)], working_dir=cwd)
        else:
            self._runner.start(exe, ["-c", ed.toPlainText()], working_dir=cwd)

    def _on_run_finished(self, code: int) -> None:
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText(f"Exited with code {code}")

    def _append_console(self, text: str) -> None:
        self.console.insertPlainText(text)

    def _close_tab(self, index: int) -> None:
        w = self.tabs.widget(index)
        if isinstance(w, CodeTextEdit) and w.document().isModified():
            ans = QMessageBox.question(
                self,
                "Unsaved File",
                f"Save changes to {self._tab_titles.get(w, 'file')} before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            if ans == QMessageBox.StandardButton.Save and self._save_editor(w) is None:
                return
        if w is not None:
            self._tab_paths.pop(w, None)
            self._tab_titles.pop(w, None)
            self.tabs.removeTab(index)
            w.deleteLater()
