"""Thread-safe QThread worker with cooperative cancellation and signature-based callbacks."""

from __future__ import annotations

import inspect
import threading
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QThread, Signal


class TaskWorker(QThread):
    """Runs a pure-Python callable off the Qt GUI thread with progress, logs, and cancel."""

    progress = Signal(int, str)
    log_message = Signal(str, bool)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._func = func
        self._args = args
        self._kwargs = dict(kwargs)
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the running task."""
        self.cancel_event.set()

    def _emit_progress(self, value: int, desc: str) -> None:
        self.progress.emit(max(0, min(100, int(value))), str(desc))

    def _emit_log(self, message: str, is_error: bool = False) -> None:
        self.log_message.emit(str(message), bool(is_error))

    def run(self) -> None:
        try:
            sig = inspect.signature(self._func)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

            kwargs = dict(self._kwargs)
            if "progress_callback" in params or accepts_var_kw:
                kwargs.setdefault("progress_callback", self._emit_progress)
            if "log_callback" in params or accepts_var_kw:
                kwargs.setdefault("log_callback", self._emit_log)
            if "cancel_event" in params or accepts_var_kw:
                kwargs.setdefault("cancel_event", self.cancel_event)

            result = self._func(*self._args, **kwargs)
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.succeeded.emit(result)
        except InterruptedError:
            self.log_message.emit("Task cancelled by user.", False)
            self.cancelled.emit()
        except Exception as exc:
            tb = traceback.format_exc()
            self.log_message.emit(f"Worker error: {exc}\n{tb}", True)
            self.failed.emit(str(exc))
