r"""Measure whether a long-lived SQLite (WAL) connection to a DB on a network share survives a PC sleep.

Why: after an overnight sleep the app's connection to its NAS-hosted DB failed EVERY write at once while
a fresh connection worked (74 files deleted, none recorded). This probe reproduces that in isolation, on
a throwaway DB, and reports the exact error plus whether reconnecting heals it (what the app now does on
resume and on a failed index write).

Usage (dev checkout):
    .venv/Scripts/python.exe scripts/smb_sleep_probe.py <folder on the share>
Then put the PC to sleep for a while (the longer, the closer to the real case — minutes at least),
wake it, and press Enter. The scratch DB is deleted at the end."""
import sqlite3
import sys
import time
import uuid
from pathlib import Path


def _open(db: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db, timeout=3)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")               # same mode as the app's store
    return conn


def _write(conn: sqlite3.Connection, tag: str) -> str:
    t0 = time.monotonic()
    try:
        conn.execute("INSERT INTO t (tag, at) VALUES (?, ?)", (tag, time.time()))
        conn.commit()
        return f"OK ({time.monotonic() - t0:.2f}s)"
    except sqlite3.Error as e:
        return f"FAILED after {time.monotonic() - t0:.2f}s: {type(e).__name__}: {e}"


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(__doc__)
        return 2
    db = Path(sys.argv[1]) / f".dupless-sleep-probe-{uuid.uuid4().hex[:8]}.sqlite"
    conn = _open(db)
    conn.execute("CREATE TABLE t (tag TEXT, at REAL)")
    conn.commit()
    print(f"scratch DB: {db}")
    print("write before sleep:", _write(conn, "before"))
    t_wall, t_mono = time.time(), time.monotonic()
    input("Now SLEEP the PC, wake it, then press Enter... ")
    print(f"elapsed: {time.time() - t_wall:.0f}s wall, {time.monotonic() - t_mono:.0f}s monotonic")
    print("write on the OLD connection:", _write(conn, "after-old"))
    try:
        conn.close()
    except sqlite3.Error:
        pass
    fresh = _open(db)
    print("write on a FRESH connection:", _write(fresh, "after-fresh"))
    print("rows:", fresh.execute("SELECT tag FROM t").fetchall())
    fresh.close()
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
