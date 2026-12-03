"""UI actions: open in VLC and delete files (to the system Trash; PERMANENT where Windows bypasses
the Recycle Bin — network/removable drive, bin disabled, file too big — the UI confirms that).
Logic separated from Qt to keep it testable. KEEP never reaches here (filtered by the model)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from dupdetect.store import FingerprintStore
from dupdetect.store.store import _is_mount, _missing_on_online_volume


def find_vlc() -> str | None:
    """Locates vlc.exe: DUPDETECT_VLC env var -> PATH -> typical Windows paths."""
    env = os.environ.get("DUPDETECT_VLC")
    if env and os.path.isfile(env):
        return env
    which = shutil.which("vlc")
    if which:
        return which
    for p in (r"C:\Program Files\VideoLAN\VLC\vlc.exe",
              r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"):
        if os.path.isfile(p):
            return p
    return None


def open_in_vlc(path: str) -> None:
    """Opens `path` in VLC; if VLC is not found, falls back to the OS default player."""
    vlc = find_vlc()
    if vlc:
        subprocess.Popen([vlc, os.path.normpath(path)])
    else:
        os.startfile(os.path.normpath(path))            # type: ignore[attr-defined]  # Windows


def find_brave() -> str | None:
    """Locate brave.exe: DUPDETECT_BROWSER -> PATH -> typical Windows install paths."""
    env = os.environ.get("DUPDETECT_BROWSER")
    if env and os.path.isfile(env):
        return env
    which = shutil.which("brave")
    if which:
        return which
    for p in (r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
              r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe")):
        if os.path.isfile(p):
            return p
    return None


def _private_flag(exe: str) -> str:
    """'Private window' flag for the browser family (inferred from the exe name).
    Firefox and Edge use their own flags; the rest (Brave/Chrome/Chromium/Vivaldi) are Chromium."""
    name = os.path.basename(exe).lower()
    if "firefox" in name:
        return "-private-window"
    if "msedge" in name or name == "edge.exe":
        return "--inprivate"
    if "opera" in name:
        return "--private"
    return "--incognito"                                 # brave, chrome, chromium, vivaldi…


def _default_browser() -> str | None:
    """Path to the user's default browser, read from the Windows registry (the user's https
    choice). None if it can't be determined (non-Windows, missing key, odd ProgId)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                r"SOFTWARE\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice") as k:
            progid = winreg.QueryValueEx(k, "ProgId")[0]
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, progid + r"\shell\open\command") as k:
            cmd = winreg.QueryValueEx(k, None)[0]         # e.g.  "C:\...\app.exe" -- "%1"
    except (OSError, ImportError):
        return None
    import shlex
    try:
        exe = shlex.split(cmd, posix=False)[0].strip('"')  # exe = first token (quoted)
    except ValueError:
        return None
    return exe if os.path.isfile(exe) else None


def web_search(query: str) -> None:
    """Opens a Google search for `query` in a PRIVATE WINDOW: Brave if installed, otherwise the
    OS default browser (also private). Last resort if none is detected: default browser without
    private mode (webbrowser). Only opens a normal web search."""
    from urllib.parse import quote_plus
    url = "https://www.google.com/search?q=" + quote_plus(query)
    exe = find_brave() or _default_browser()
    if exe:
        subprocess.Popen([exe, _private_flag(exe), url])
    else:
        import webbrowser
        webbrowser.open(url)                             # no private mode: no browser detected


_DRIVE_REMOTE = 4                                       # GetDriveTypeW: a mapped network drive


def _drive_type(root: str) -> int:
    """Windows GetDriveTypeW for a drive root like 'M:\\' (isolated so tests can fake it)."""
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(root)


def is_network_path(path: str) -> bool:
    """True if `path` lives on a UNC share or a MAPPED NETWORK DRIVE. Windows has NO Recycle Bin
    there: send2trash's shell call deletes such a file PERMANENTLY (measured on a mapped NAS drive:
    gone, not in the Recycle Bin) — so the UI must warn and get an explicit acknowledgement. Detected
    from the OS (drive type), never from the path's look: a drive letter can map anywhere.
    Non-Windows -> False (the XDG/macOS Trash handles other mounts)."""
    if sys.platform != "win32":
        return False
    p = path.replace("/", "\\")
    if p.startswith("\\\\?\\"):                         # long-path form: \\?\UNC\srv\share or \\?\C:\...
        p = p[4:]
        if p.upper().startswith("UNC\\"):
            return True
    elif p.startswith("\\\\"):
        return True                                     # plain UNC \\server\share\...
    if len(p) >= 2 and p[1] == ":":
        try:
            return _drive_type(p[0] + ":\\") == _DRIVE_REMOTE
        except Exception:                               # noqa: BLE001 — no kernel32: treat as local
            return False
    return False


_DRIVE_REMOVABLE = 2                                    # GetDriveTypeW: USB stick / SD card


def _recycle_bin_capacity(root: str) -> int | None:
    """Max bytes the Recycle Bin of drive `root` ('C:\\') accepts: 0 if the bin is DISABLED there
    (NukeOnDelete), None if unknown. Windows deletes a file LARGER than this permanently and silently
    (measured: C: ~48 GB, L: ~2 TB here). Read from the per-volume Explorer settings
    (HKCU\\...\\BitBucket\\Volume\\{GUID}: MaxCapacity in MB). Never raises."""
    try:
        import ctypes
        import winreg
        buf = ctypes.create_unicode_buffer(64)
        if not ctypes.windll.kernel32.GetVolumeNameForVolumeMountPointW(root, buf, len(buf)):
            return None
        guid = buf.value[buf.value.index("{"):buf.value.index("}") + 1]
        key = rf"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume\{guid}"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            if winreg.QueryValueEx(k, "NukeOnDelete")[0]:
                return 0
            return int(winreg.QueryValueEx(k, "MaxCapacity")[0]) * (1 << 20)
    except (OSError, ValueError, ImportError, AttributeError):
        return None


def permanent_delete_reason(path: str, size: int) -> str | None:
    """Why deleting `path` would bypass the Recycle Bin — PERMANENT and silent with send2trash — or None
    when it goes to the Recycle Bin (restorable). Windows has no Recycle Bin on a network drive or a
    REMOVABLE drive (USB stick / SD card), none on a drive where it is disabled, and permanently deletes
    a file larger than the drive's Recycle Bin. Detected from the OS, never from the path's look. Unknown
    -> None (no claim). Non-Windows -> None (the XDG/macOS Trash handles other mounts)."""
    if is_network_path(path):
        return "network drive"
    if sys.platform != "win32":
        return None
    p = path.replace("/", "\\")
    if p.startswith("\\\\?\\"):
        p = p[4:]
    if len(p) < 2 or p[1] != ":":
        return None
    root = p[0] + ":\\"
    try:
        if _drive_type(root) == _DRIVE_REMOVABLE:
            return "removable drive"
    except Exception:                                   # noqa: BLE001 — no kernel32: no claim
        return None
    cap = _recycle_bin_capacity(root)
    if cap == 0:
        return "Recycle Bin disabled on this drive"
    if cap is not None and int(size or 0) > cap:
        return f"larger than this drive's Recycle Bin ({cap / (1 << 30):.0f} GB max)"
    return None


@dataclass
class DeleteResult:
    deleted: list[str]
    errors: list[tuple[str, str]]                       # (path, message)
    freed_bytes: int
    already_gone: list[str] = field(default_factory=list)   # listed, but already gone from disk
    # Gone from disk (in `deleted` / `already_gone`) but the index update failed even after a fresh
    # connection: (path, error). The row lingers until the disk reconcile (prune_missing_files) heals it.
    unrecorded: list[tuple[str, str]] = field(default_factory=list)
    cleanup_error: str | None = None                    # prune_singleton_clusters failed (reported)


def _really_gone(path: str, exists) -> bool:
    """Is `path` gone from an ONLINE volume (a real deletion, not an offline NAS)? Same fail-safe
    guard as prune_missing_files, so a disconnected drive never reads as 'already deleted'."""
    return bool(_missing_on_online_volume([path], exists, os.path.isdir, _is_mount))


def delete_files(store: FingerprintStore, files: list[tuple[str, int]], *,
                 exists=os.path.exists) -> DeleteResult:
    """Sends `files` = [(path, size)] to the system Trash (Recycle Bin on Windows, XDG Trash on
    Linux, Trash on macOS) via send2trash. Usually recoverable; but where Windows bypasses the Recycle
    Bin (network/removable drive, bin disabled, file larger than the bin) the shell deletes PERMANENTLY
    — the UI confirms that explicitly (`permanent_delete_reason`) and the audit row says 'permanent',
    never 'trash'. After each: audits it
    (`record_deletion`) and REMOVES it from the index (`forget_file`: row + matches + cluster + .npy)
    so no ghost lingers. Must NEVER receive a KEEP (the model blocks it).

    A file already gone from an online volume is forgotten as `already_gone` (no error, no audit: we
    didn't delete it). A send2trash error after which the file is gone counts as deleted — otherwise
    its row stayed and every retry failed with "[Errno 2] ... '\\\\?\\M:\\...'" (send2trash's
    long-path form). `exists` is injectable for the offline-volume guard in tests.

    Once the bytes are gone the file IS deleted, whatever happens to the index: a failed index update
    goes to `unrecorded`, never `errors` (it used to be an error that kept the row, so the UI redrew
    74 permanently deleted files as if nothing had happened). The update is retried once on a fresh
    connection (`store.reconnect`) — the dead-handle-after-sleep case on an SMB-hosted DB."""
    from send2trash import send2trash

    res = DeleteResult(deleted=[], errors=[], freed_bytes=0)
    for path, size in files:
        if not exists(path) and _really_gone(path, exists):
            res.already_gone.append(path)
            err = _update_index(store, lambda p=path: _forget(store, p))
        else:
            err = _delete_one(store, path, size, res, send2trash, exists)
        if err:
            res.unrecorded.append((path, err))
    if res.deleted or res.already_gone:
        # A cluster left with 1 file is no longer a duplicate group: prune it so
        # it does not appear in the list (the remaining keep is intact in `files` and on disk).
        res.cleanup_error = _update_index(store, store.prune_singleton_clusters)
    return res


def _delete_one(store: FingerprintStore, path: str, size: int, res: DeleteResult,
                send2trash, exists) -> str | None:
    """Deletes one present file into `res` (deleted/freed, or errors if it is still there). Returns the
    index-update error to report as `unrecorded`, else None."""
    dest = "permanent" if permanent_delete_reason(path, size) else "trash"   # decided BEFORE deleting
    try:
        send2trash(os.path.normpath(path))
    except Exception as e:                              # noqa: BLE001
        if not _really_gone(path, exists):              # still there, or the volume is offline
            res.errors.append((path, str(e)))
            return None
    res.deleted.append(path)                            # the bytes are gone: deleted, whatever follows
    res.freed_bytes += int(size or 0)
    # Two writes, each retried on its own: retrying them as a pair would duplicate a committed audit row.
    err = _update_index(store, lambda: store.record_deletion(path, dest, size))
    return _update_index(store, lambda: _forget(store, path)) or err


def _forget(store: FingerprintStore, path: str) -> None:
    """A deleted file leaves the WHOLE index: its record/matches/cluster (forget_file) and its Problems
    row (the corrupt / index-to-rebuild tabs delete through here too) — one commit, idempotent."""
    store.forget_file(path, commit=False)
    store.clear_problem(path)                           # commits both


def _update_index(store: FingerprintStore, write) -> str | None:
    """Runs an index write; on a database error reopens the connection ONCE and retries. Returns None on
    success, else the error text (reported by the caller — a delete must never raise out of the UI)."""
    import sqlite3
    try:
        write()
        return None
    except sqlite3.Error:
        pass
    except Exception as e:                              # noqa: BLE001 — not a dead handle: no retry
        return str(e)
    try:
        store.reconnect()
        write()
        return None
    except Exception as e:                              # noqa: BLE001
        return str(e)


def apply_thresholds(theta_v: float, theta_a: float, config_path: str | None = None,
                     store=None) -> str:
    """Writes the recalibrated thresholds (only θv/θa, which is what suggest_thresholds sweeps).
    With no explicit path: in the FROZEN app the bundled config is READ-ONLY, so it writes a per-user
    OVERRIDE in the data dir (load_thresholds prefers it) instead of crashing with WinError 5; in dev
    it writes the repo config as before. When `store` is given, the new θ are ALSO re-applied to the
    already-scanned results (re-decides existing matches from their stored signals + rebuilds clusters,
    cheap: no decode), so recalibration affects completed detection too, not only future scans.
    Returns the config path."""
    import sys
    from pathlib import Path

    import yaml

    from dupdetect.config import DEFAULT_CONFIG, effective_config_path, user_thresholds_path
    src = Path(config_path) if config_path else effective_config_path()    # base on the current config
    with open(src, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["video"]["theta_v"] = float(theta_v)
    raw["audio"]["theta_a"] = float(theta_a)
    if config_path:
        dst = Path(config_path)
    elif getattr(sys, "frozen", False):
        dst = user_thresholds_path()                  # bundled config is read-only -> per-user override
    else:
        dst = Path(DEFAULT_CONFIG)                     # dev: repo config (writable), as before
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    if store is not None:                             # re-apply the new θ to ALREADY-scanned results too
        from dupdetect.config import Thresholds
        from dupdetect.pipeline.calibrate import apply_thresholds_to_store
        apply_thresholds_to_store(store, Thresholds(raw=raw))
    return str(dst)
