"""The windowed (no-console) app must leave a persistent record of what went wrong. Each case runs in a
SUBPROCESS: setup_app_log rewires sys.excepthook / threading.excepthook / faulthandler / stdio for the
whole process, which must not leak into pytest's own (pytest uses faulthandler too)."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest


def _run(tmp_path, body: str = "", setup: str = "") -> subprocess.CompletedProcess:
    env = {**os.environ, "DUPDETECT_DATA_DIR": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"}
    code = textwrap.dedent(f"""
        import sys
        sys.stdout = None; sys.stderr = None          # what a windowed frozen app gets
        from dupdetect import applog
        path = applog.setup_app_log({setup})
    """) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          timeout=60)


def test_windowed_app_logs_prints_slot_and_thread_exceptions(tmp_path):
    """print() output, an exception raised in a Qt slot (Qt hands it to sys.excepthook and keeps
    running — it used to vanish) and one in a worker thread all land in logs/app.log."""
    pytest.importorskip("PySide6")
    r = _run(tmp_path, """
        import threading
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        print("hello from print")
        app = QApplication([])
        QTimer.singleShot(0, lambda: {}["missing-key-in-slot"])
        QTimer.singleShot(50, app.quit)
        app.exec()
        t = threading.Thread(target=lambda: 1 / 0, name="worker-x"); t.start(); t.join()
    """)
    assert r.returncode == 0, r.stderr
    log = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    assert "started (pid" in log
    assert "hello from print" in log
    assert "Unhandled exception" in log and "missing-key-in-slot" in log
    assert "worker-x" in log and "ZeroDivisionError" in log


def test_app_log_rolls_over_past_the_size_cap(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "app.log").write_text("x" * 100, encoding="utf-8")
    r = _run(tmp_path, setup="max_bytes=10")
    assert r.returncode == 0, r.stderr
    assert (logs / "app.log.1").read_text(encoding="utf-8") == "x" * 100   # previous run kept once
    assert "started (pid" in (logs / "app.log").read_text(encoding="utf-8")
