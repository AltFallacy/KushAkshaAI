# SPDX-License-Identifier: Apache-2.0

"""Reusable asynchronous job execution (QThreadPool workers & QProcess runner)."""

from __future__ import annotations

import logging
import os
import threading
import traceback
from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import (
    QObject,
    QProcess,
    QProcessEnvironment,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
)

logger = logging.getLogger(__name__)

_FOREIGN_PYTHONPATH_MARKERS = ("/opt/ros/",)


def sanitize_env(
    base_env: Mapping[str, str] | None = None,
    overrides: Mapping[str, str] | None = None,
    *,
    strip_markers: tuple[str, ...] = _FOREIGN_PYTHONPATH_MARKERS,
) -> dict[str, str]:
    """Return a clean environment dict with foreign PYTHONPATH entries removed."""
    env = dict(os.environ if base_env is None else base_env)
    py_path = env.get("PYTHONPATH", "")
    if py_path:
        kept = [
            entry
            for entry in py_path.split(os.pathsep)
            if entry and not any(marker in entry for marker in strip_markers)
        ]
        if kept:
            env["PYTHONPATH"] = os.pathsep.join(kept)
        else:
            env.pop("PYTHONPATH", None)

    if overrides:
        for key, value in overrides.items():
            env[str(key)] = str(value)
    return env


class JobSignals(QObject):
    """Qt signal bundle emitted by FunctionWorker."""

    started = Signal(str)
    progress = Signal(int, str)
    result = Signal(object)
    error = Signal(str, str)  # (message, traceback)
    finished = Signal(str)
    cancelled = Signal(str)


class JobHandle:
    """Lifecycle handle returned when submitting a background task."""

    def __init__(self, name: str, cancel_event: threading.Event, signals: JobSignals) -> None:
        self.name = name
        self._cancel_event = cancel_event
        self.signals = signals

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()


class FunctionWorker(QRunnable):
    """Executes a Python callable on QThreadPool with progress & cancel hooks."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        # Disable C++ auto-delete so QThreadPool does not free the QRunnable on
        # a worker thread while PySide6/shiboken still holds references; JobManager
        # retains and releases the worker safely on the main thread.
        self.setAutoDelete(False)
        self.name = name
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._cancel_event = threading.Event()
        self.signals = JobSignals()
        self.handle = JobHandle(name, self._cancel_event, self.signals)

    def _report_progress(self, percent: int, message: str = "") -> None:
        self.signals.progress.emit(int(percent), str(message))

    def run(self) -> None:
        self.signals.started.emit(self.name)
        try:
            call_kwargs = dict(self._kwargs)
            if call_kwargs.pop("_inject_hooks", False):
                call_kwargs["progress_cb"] = self._report_progress
                call_kwargs["cancel_event"] = self._cancel_event
            value = self._fn(*self._args, **call_kwargs)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.exception("Background job %r failed", self.name)
            self.signals.error.emit(str(exc), tb)
        else:
            if self._cancel_event.is_set():
                self.signals.cancelled.emit(self.name)
            else:
                self.signals.result.emit(value)
        finally:
            self.signals.finished.emit(self.name)


class JobManager(QObject):
    """Thin wrapper over QThreadPool tracking active jobs for clean UX."""

    def __init__(
        self,
        thread_pool: QThreadPool | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pool = thread_pool if thread_pool is not None else QThreadPool.globalInstance()
        self._active: dict[str, JobHandle] = {}
        self._workers: dict[int, FunctionWorker] = {}

    def submit(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        inject_hooks: bool = False,
        on_progress: Callable[[int, str], Any] | None = None,
        on_result: Callable[[Any], Any] | None = None,
        on_error: Callable[[str, str], Any] | None = None,
        on_finished: Callable[[str], Any] | None = None,
        on_cancelled: Callable[[str], Any] | None = None,
        **kwargs: Any,
    ) -> JobHandle:
        if inject_hooks:
            kwargs["_inject_hooks"] = True
        worker = FunctionWorker(name, fn, *args, **kwargs)
        worker.signals.setParent(self)
        handle = worker.handle
        if on_progress is not None:
            worker.signals.progress.connect(on_progress)
        if on_result is not None:
            worker.signals.result.connect(on_result)
        if on_error is not None:
            worker.signals.error.connect(on_error)
        if on_cancelled is not None:
            worker.signals.cancelled.connect(on_cancelled)
        if on_finished is not None:
            worker.signals.finished.connect(on_finished)
        wid = id(worker)
        self._active[name] = handle
        self._workers[wid] = worker

        def _cleanup(job_name: str, worker_id: int = wid) -> None:
            if self._active.get(job_name) is handle:
                self._active.pop(job_name, None)
            w = self._workers.pop(worker_id, None)
            if w is not None:
                w.signals.deleteLater()

        worker.signals.finished.connect(_cleanup, Qt.ConnectionType.QueuedConnection)
        self._pool.start(worker)
        return handle

    @property
    def active_count(self) -> int:
        return len(self._active)

    def cancel_all(self) -> None:
        for handle in list(self._active.values()):
            handle.cancel()

    def wait_for_done(self, timeout_ms: int = 5000) -> bool:
        return self._pool.waitForDone(timeout_ms)


class SubprocessRunner(QObject):
    """Managed QProcess runner with sanitized env and stdout/stderr streaming."""

    started = Signal()
    stdout_received = Signal(str)
    stderr_received = Signal(str)
    finished = Signal(int)  # exit code
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._process = QProcess(self)
        self._process.started.connect(self.started)
        self._process.readyReadStandardOutput.connect(self._on_stdout)
        self._process.readyReadStandardError.connect(self._on_stderr)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)

    @property
    def is_running(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    def start(
        self,
        program: str,
        arguments: list[str],
        *,
        working_dir: str | None = None,
        env_overrides: Mapping[str, str] | None = None,
    ) -> None:
        if self.is_running:
            raise RuntimeError("Subprocess is already running")
        if working_dir:
            self._process.setWorkingDirectory(working_dir)

        clean_env = sanitize_env(overrides=env_overrides)
        qenv = QProcessEnvironment()
        for key, value in clean_env.items():
            qenv.insert(key, value)
        self._process.setProcessEnvironment(qenv)
        self._process.start(program, arguments)

    def terminate(self, kill_timeout_ms: int = 2000) -> None:
        if not self.is_running:
            return
        self._process.terminate()
        if not self._process.waitForFinished(kill_timeout_ms):
            self._process.kill()
            self._process.waitForFinished(1000)

    def wait_for_finished(self, timeout_ms: int = 5000) -> bool:
        return self._process.waitForFinished(timeout_ms)

    def _on_stdout(self) -> None:
        data = bytes(self._process.readAllStandardOutput().data()).decode("utf-8", errors="replace")
        if data:
            self.stdout_received.emit(data)

    def _on_stderr(self) -> None:
        data = bytes(self._process.readAllStandardError().data()).decode("utf-8", errors="replace")
        if data:
            self.stderr_received.emit(data)

    def _on_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self.finished.emit(int(exit_code))

    def _on_error(self, error: QProcess.ProcessError) -> None:
        self.error_occurred.emit(f"Process error: {error.name}")
