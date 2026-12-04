"""Persistent app log for the desktop UI: <data dir>/logs/app.log.

The installed app is a WINDOWED executable (no console): sys.stdout/sys.stderr are None, so every
print(), every traceback of an exception raised in a Qt slot (Qt hands it to sys.excepthook and keeps
running) and every native crash vanished without a trace — a delete that failed 74 times left nothing
to read. This module routes all of that to one file the user can send back:
  * uncaught exceptions (main thread, Qt slots, worker threads) -> logged with a timestamp + traceback;
  * print() output, when there is no console (frozen windowed app);
  * native crashes (torch/CUDA, faiss, a segfault) -> faulthandler dumps the Python stack;
  * `logging.getLogger("dupdetect...")` records.
Only the GUI process writes app.log (single instance); scan/watch workers are captured by their panels.
Size-capped: rolled to app.log.1 at startup once it passes `max_bytes`. Never raises."""
from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
from pathlib import Path

from dupdetect import __version__, runtime

_LOG_FILE = None                                        # kept open (and alive) for faulthandler


def log_dir() -> Path:
    return runtime.app_data_dir() / "logs"


def setup_app_log(name: str = "app", max_bytes: int = 2 << 20) -> Path | None:
    """Open <log_dir>/<name>.log and wire excepthooks, faulthandler and the 'dupdetect' logger to it.
    Returns the log path, or None if it could not be opened (logging is best-effort, never fatal)."""
    global _LOG_FILE
    path = log_dir() / f"{name}.log"
    if _LOG_FILE is not None:                           # once per process (hooks/handler not stacked)
        return Path(_LOG_FILE.name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > max_bytes:
            os.replace(path, path.with_name(path.name + ".1"))
        f = open(path, "a", encoding="utf-8", buffering=1, errors="backslashreplace")
    except OSError:
        return None
    _LOG_FILE = f
    if sys.stdout is None:                              # windowed frozen app: print() -> the log
        sys.stdout = f
    if sys.stderr is None:
        sys.stderr = f
    log = logging.getLogger("dupdetect")
    handler = logging.StreamHandler(f)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.info("=== Dupless Video %s started (pid %d) ===", __version__, os.getpid())

    prior_hook = sys.excepthook

    def _excepthook(exc_type, exc, tb):
        log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
        if sys.stderr is not f:                         # a console exists (dev): show it there too
            prior_hook(exc_type, exc, tb)

    def _thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        log.critical("Unhandled exception in thread %s",
                     getattr(args.thread, "name", "?"), exc_info=(args.exc_type, args.exc_value,
                                                                  args.exc_traceback))

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    try:
        faulthandler.enable(file=f)
    except (OSError, ValueError, RuntimeError):
        pass                                            # no usable fileno: the rest still works
    return path
