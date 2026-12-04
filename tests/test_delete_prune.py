"""Deleting the worse copy in a duplicate pair resolves the cluster: the group (1 member) is removed
from the duplicates list, but the remaining KEEP is NOT touched (still in `files` and on disk)."""
from __future__ import annotations

import os

import numpy as np

from dupdetect.models import Probe, Quality, Record
from dupdetect.store import FingerprintStore
from dupdetect.ui.data import load_clusters


def _rec(p, sz=1_000_000_000):
    return Record(path=p, mtime=0.0, size=sz,
                  probe=Probe(3600.0, 1920, 1080, "h264", 5000, []),
                  content_hash="h" + p, global_vec=np.zeros(8, np.float32),
                  window_vecs=np.zeros((2, 8), np.float32),
                  embeddings=np.zeros((3, 8), np.float16), audio_fp=np.zeros(1, np.uint32),
                  scene_cuts=np.zeros(1, np.float32), quality=Quality(lang_detected="eng"))


def test_prune_singleton_clusters(tmp_path):
    s = FingerprintStore(tmp_path / "x.sqlite")
    for p in ("/K", "/D"):
        s.save(_rec(p), "fv")
    s.save_cluster(0, "/K", is_keep=True)
    s.save_cluster(0, "/D", is_keep=False)
    s.forget_file("/D")                       # remove D from cluster -> leaves {K}
    s.prune_singleton_clusters()
    assert load_clusters(s) == []             # cluster resolved -> off the list
    assert s.load("/K") is not None           # the keep is still intact
    s.close()


def test_delete_files_prunes_and_preserves_keep(tmp_path, monkeypatch):
    from dupdetect.ui import actions

    keep = tmp_path / "K.mkv"; disc = tmp_path / "D.mkv"
    keep.write_bytes(b"k"); disc.write_bytes(b"d")
    s = FingerprintStore(tmp_path / "y.sqlite")
    s.save(_rec(str(keep)), "fv"); s.save(_rec(str(disc)), "fv")
    s.save_cluster(0, str(keep), is_keep=True)
    s.save_cluster(0, str(disc), is_keep=False)

    monkeypatch.setattr("send2trash.send2trash", lambda p: None)   # don't touch the real Trash
    res = actions.delete_files(s, [(str(disc), 10)])   # always to Trash (recoverable)
    assert res.deleted == [str(disc)]
    assert load_clusters(s) == []             # resolved pair is removed from the duplicates list
    assert keep.exists()                       # the KEEP is NOT deleted from disk
    assert s.load(str(keep)) is not None       # nor from the store
    s.close()


def _pair(tmp_path):
    """A KEEP + discard pair in a fresh store; returns (store, keep, disc)."""
    keep = tmp_path / "K.mkv"; disc = tmp_path / "D.mkv"
    keep.write_bytes(b"k"); disc.write_bytes(b"d")
    s = FingerprintStore(tmp_path / "z.sqlite")
    s.save(_rec(str(keep)), "fv"); s.save(_rec(str(disc)), "fv")
    s.save_cluster(0, str(keep), is_keep=True)
    s.save_cluster(0, str(disc), is_keep=False)
    return s, keep, disc


def test_delete_files_forgets_a_file_already_gone(tmp_path, monkeypatch):
    """A listed file that is ALREADY gone from an online volume (deleted outside the app, or by an
    earlier attempt that errored after the bytes were removed) must leave the list — not fail forever
    with '[Errno 2] ... \\\\?\\M:\\...' on every retry (send2trash's long-path form)."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    disc.unlink()
    calls = []
    monkeypatch.setattr("send2trash.send2trash", calls.append)
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.already_gone == [str(disc)] and res.errors == [] and res.deleted == []
    assert calls == []                                    # nothing to send to the Trash
    assert load_clusters(s) == []                         # ghost row gone, pair resolved
    assert s.conn.execute("SELECT COUNT(*) FROM deletions").fetchone()[0] == 0   # not OUR deletion
    s.close()


def test_delete_files_keeps_a_missing_file_on_an_offline_volume(tmp_path, monkeypatch):
    """Fail-SAFE: if the file's volume is unreachable (NAS disconnected), a missing file is NOT
    forgotten — it reports an error and stays listed (same guard as prune_missing_files)."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    monkeypatch.setattr("send2trash.send2trash", lambda p: (_ for _ in ()).throw(OSError("offline")))
    res = actions.delete_files(s, [(str(disc), 10)], exists=lambda p: False)   # whole volume offline
    assert res.deleted == [] and res.already_gone == [] and len(res.errors) == 1
    assert s.load(str(disc)) is not None                  # still indexed
    s.close()


def test_delete_files_counts_a_shell_error_when_the_file_is_gone(tmp_path, monkeypatch):
    """The shell can remove the bytes and still report an error (seen on network shares). The file is
    gone either way: record + forget it instead of stranding a row that errors on every retry."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)

    def _removes_then_fails(p):
        os.remove(p)
        raise OSError(120, "reported failure")
    monkeypatch.setattr("send2trash.send2trash", _removes_then_fails)
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.deleted == [str(disc)] and res.errors == []
    assert s.conn.execute("SELECT COUNT(*) FROM deletions").fetchone()[0] == 1
    assert load_clusters(s) == []
    s.close()


def _broken_index(s, monkeypatch):
    """Make every index write fail the way a long-lived SQLite handle on an SMB share does after the PC
    sleeps (the handle is dead; the error is immediate, not a lock wait)."""
    import sqlite3

    def _fail(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    for name in ("record_deletion", "forget_file", "prune_singleton_clusters"):
        monkeypatch.setattr(s, name, _fail)


def test_delete_files_reports_a_deleted_file_even_if_the_index_write_fails(tmp_path, monkeypatch):
    """The bytes are GONE (permanently, on a NAS): the file must be reported as DELETED even when the
    index update after it fails. Before, it was reported as an error and its row stayed, so the UI
    redrew the list unchanged ("I clicked Delete and nothing happened") while 74 files were already
    gone. The failed index update is reported separately (`unrecorded`) for the disk reconcile to heal."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    monkeypatch.setattr("send2trash.send2trash", os.remove)
    _broken_index(s, monkeypatch)
    monkeypatch.setattr(s, "reconnect", lambda: None)      # the retry hits the same dead index
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.deleted == [str(disc)] and res.freed_bytes == 10
    assert res.errors == []                                # nothing is still on disk
    assert [p for p, _ in res.unrecorded] == [str(disc)]
    assert "disk I/O error" in res.unrecorded[0][1]
    assert res.cleanup_error and "disk I/O error" in res.cleanup_error   # reported, never raised
    assert keep.exists()


def test_delete_files_already_gone_with_a_dead_index_does_not_raise(tmp_path, monkeypatch):
    """The 'already gone' branch forgot the row OUTSIDE any guard: with a dead index handle it raised
    out of a Qt slot, where a windowed app loses the traceback (the click did literally nothing)."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    disc.unlink()
    _broken_index(s, monkeypatch)
    monkeypatch.setattr(s, "reconnect", lambda: None)
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.already_gone == [str(disc)] and res.errors == []
    assert [p for p, _ in res.unrecorded] == [str(disc)]


def test_delete_files_reconnects_once_and_records_the_deletion(tmp_path, monkeypatch):
    """A dead index handle (SMB session dropped while the PC slept, NAS reboot) heals with a FRESH
    connection — measured: a new connection to the same DB writes fine. delete_files reopens once and
    retries the index update, so the deletion is audited and the row forgotten in the same click."""
    import sqlite3

    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    monkeypatch.setattr("send2trash.send2trash", os.remove)
    real_record = FingerprintStore.record_deletion

    def _dead(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(s, "record_deletion", _dead)       # instance attr: dies until reconnect()
    real_reconnect = s.reconnect

    def _reconnect():
        real_reconnect()
        monkeypatch.setattr(s, "record_deletion", lambda *a: real_record(s, *a))
    monkeypatch.setattr(s, "reconnect", _reconnect)
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.deleted == [str(disc)] and res.unrecorded == [] and res.errors == []
    assert s.conn.execute("SELECT COUNT(*) FROM deletions").fetchone()[0] == 1
    assert load_clusters(s) == []
    s.close()


def test_delete_files_retry_does_not_duplicate_the_audit_row(tmp_path, monkeypatch):
    """The audit row committed, then forgetting the row hit a dead handle: the retry must redo ONLY the
    forget, not insert a second audit row."""
    import sqlite3

    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    monkeypatch.setattr("send2trash.send2trash", os.remove)
    real_forget = FingerprintStore.forget_file
    fails = [1]

    def _forget_once(p, commit=True):
        if fails and fails.pop():
            raise sqlite3.OperationalError("disk I/O error")
        return real_forget(s, p, commit)
    monkeypatch.setattr(s, "forget_file", _forget_once)
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.deleted == [str(disc)] and res.unrecorded == []
    assert s.conn.execute("SELECT COUNT(*) FROM deletions").fetchone()[0] == 1
    assert load_clusters(s) == []
    s.close()


def test_delete_files_also_clears_the_problem_record(tmp_path, monkeypatch):
    """Files listed in the Problems tabs (corrupt / index to rebuild) go through the same delete: once
    deleted (or found already gone) their `problems` row must go too, with the real size audited."""
    from dupdetect.ui import actions

    s = FingerprintStore(tmp_path / "p.sqlite")
    bad = tmp_path / "bad.mkv"; bad.write_bytes(b"xx")
    gone = tmp_path / "gone.mkv"                          # never on disk: already gone
    s.save_problem(str(bad), "moov atom not found")
    s.save_problem(str(gone), "timeout")
    monkeypatch.setattr("send2trash.send2trash", os.remove)
    res = actions.delete_files(s, [(str(bad), 2), (str(gone), 0)])
    assert res.deleted == [str(bad)] and res.already_gone == [str(gone)] and res.unrecorded == []
    assert s.problems() == []
    assert [r[0] for r in s.conn.execute("SELECT size FROM deletions")] == [2]   # real size audited
    s.close()


def test_store_reconnect_opens_a_fresh_working_connection(tmp_path):
    s = FingerprintStore(tmp_path / "r.sqlite")
    s.save(_rec("/K"), "fv")
    old = s.conn
    s.reconnect()
    assert s.conn is not old
    assert s.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert s.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert s.load("/K") is not None                        # row_factory restored (load uses names)
    s.close()


def test_is_network_path(monkeypatch):
    """UNC shares and mapped network drives have NO Recycle Bin on Windows (send2trash deletes them
    permanently), so the UI must know which paths those are. Local drives are not network."""
    from dupdetect.ui import actions

    monkeypatch.setattr(actions, "_drive_type", lambda root: 4 if root.upper() == "M:\\" else 3)
    monkeypatch.setattr(actions.sys, "platform", "win32")
    assert actions.is_network_path(r"\\nas\share\a.mp4")
    assert actions.is_network_path(r"M:\Media\a.mp4")
    assert not actions.is_network_path(r"L:\Media\a.mp4")
    assert not actions.is_network_path(r"\\?\L:\Media\a.mp4")       # long-path LOCAL form, not UNC


def test_permanent_delete_reason(monkeypatch):
    """Windows skips the Recycle Bin — deleting PERMANENTLY and silently — on network drives, on
    REMOVABLE drives (USB stick / SD card), on a drive whose Recycle Bin is disabled, and for a file
    LARGER than the drive's Recycle Bin. Each must be named so the dialog can warn; a normal local
    file returns None (plain Recycle Bin confirm)."""
    from dupdetect.ui import actions

    gb = 1 << 30
    types = {"M:\\": 4, "U:\\": 2, "C:\\": 3, "N:\\": 3}
    caps = {"C:\\": 48 * gb, "N:\\": 0}                    # N: has its Recycle Bin turned off
    monkeypatch.setattr(actions.sys, "platform", "win32")
    monkeypatch.setattr(actions, "_drive_type", lambda root: types[root.upper()])
    monkeypatch.setattr(actions, "_recycle_bin_capacity", lambda root: caps.get(root.upper()))
    assert "network" in actions.permanent_delete_reason(r"M:\a.mkv", 1)
    assert "removable" in actions.permanent_delete_reason(r"U:\a.mkv", 1)
    assert "disabled" in actions.permanent_delete_reason(r"N:\a.mkv", 1)
    assert "larger" in actions.permanent_delete_reason(r"C:\a.mkv", 60 * gb)
    assert actions.permanent_delete_reason(r"C:\a.mkv", 2 * gb) is None
    monkeypatch.setattr(actions.sys, "platform", "linux")
    assert actions.permanent_delete_reason("/media/a.mkv", 60 * gb) is None   # XDG Trash handles it


def test_delete_files_audits_permanent_deletion(tmp_path, monkeypatch):
    """The audit row must tell the truth: a delete that bypasses the Recycle Bin is PERMANENT."""
    from dupdetect.ui import actions

    s, keep, disc = _pair(tmp_path)
    monkeypatch.setattr("send2trash.send2trash", os.remove)
    monkeypatch.setattr(actions, "permanent_delete_reason", lambda p, size: "network drive")
    res = actions.delete_files(s, [(str(disc), 10)])
    assert res.deleted == [str(disc)]
    assert s.conn.execute("SELECT dest FROM deletions").fetchone()[0] == "permanent"
    s.close()
