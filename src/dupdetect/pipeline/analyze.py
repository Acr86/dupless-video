"""Feature extraction. M3: SPLIT BY RESOURCE.

  extract_cpu_features(path)  -> probe, hash, audio_fp, scene_cuts
       CPU/IO-bound, picklable, runs in ProcessPool (forked workers).
       Does NOT touch CUDA -> safe to fork.

  extract_gpu_features(...)   -> frames(NVDEC) + embeddings + descriptors
       GPU. ALWAYS runs in the main process, serialized, large batches.
       NEVER in a forked worker (do not cross CUDA context).

  analyze_file(...)           -> orchestrates both for ONE file (watcher).
       full_scan() instead schedules CPU and GPU separately (see fullscan.py).
"""
from __future__ import annotations

import base64
import os
import sys
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from dupdetect.config import Thresholds
from dupdetect.features.audio_fp import AUDIO_FP_VERSION, COVERAGE_VERSION, scan_audio_coverage
from dupdetect.features.embeddings import Embedder, global_descriptor, window_descriptors
from dupdetect.features.frames import DINOV2_MEAN, DINOV2_STD, decode_frames
from dupdetect.features.hashing import content_hash
from dupdetect.features.probe import ffprobe
from dupdetect.features.scenes import SCENE_ALGO_VERSION, scene_cuts_from_embeddings
from dupdetect.features.scenes import scene_cuts as detect_scene_cuts
from dupdetect.models import Probe, Quality, Record
from dupdetect.quality.camrip import cam_score
from dupdetect.quality.color import COLOR_VERSION, ColorStats
from dupdetect.store import FingerprintStore
from dupdetect.store.store import _is_mount, _missing_on_online_volume
from dupdetect.util import same_physical_file


def feature_version(embedder: Embedder, independent_scenes: bool = False,
                    audio_fp_cap_s: int = 0, audio_fp_cap_above_s: int = 0) -> str:
    """C4: combined version of ALL signals (embed + audio + scenes).
    Changing any algorithm's implementation invalidates the cache. Scene mode
    (PIX=independent ffmpeg / EMB=derived from embeddings) is included in the version,
    so A and B don't share cache. The audio fingerprint POLICY (duration-gated cap) is encoded
    too: a cap applied above a duration gate changes the fingerprint of long content -> invalidates
    old audio_fp cache (§4). Tag `G{gate}C{cap}` (gated) vs nothing (whole file always)."""
    mode = "PIX" if independent_scenes else "EMB"
    afp = f"afp{AUDIO_FP_VERSION}"
    if audio_fp_cap_s and audio_fp_cap_s > 0:               # capping active above the gate
        afp += f"G{int(audio_fp_cap_above_s)}C{int(audio_fp_cap_s)}"
    return (f"{embedder.feature_version}|{afp}|cov{COVERAGE_VERSION}|clr{COLOR_VERSION}"
            f"|scn{mode}{SCENE_ALGO_VERSION}")


def analysis_state(store: FingerprintStore, path: str, fv: str, *,
                   stable_s: float = 0.0, now: float | None = None) -> str:
    """THE freshness contract, in ONE place — the full scan and both watcher lanes consume it, so
    they can never disagree on what 'needs analysis' means (a divergence here is how mid-scan and
    watcher bookkeeping drift apart). States, in evaluation order:
      'gone'    — unstattable (vanished between listing and stat, or unreadable metadata)
      'copying' — modified within the last `stable_s` seconds (mid-copy -> retry next cycle)
      'done'    — already fresh under `fv`, OR already FAILED and unchanged since (known-corrupt:
                  don't re-decode it every sweep)
      'pending' — new or changed -> analyze
    `stable_s=0` disables the mid-copy debounce (the full scan takes files as they are);
    `now` injectable for tests."""
    try:
        st = os.stat(path)
    except OSError:
        return "gone"
    if stable_s and ((time.time() if now is None else now) - st.st_mtime) < stable_s:
        return "copying"
    if store.has_fresh(path, st, fv) or store.has_unchanged_problem(path, st):
        return "done"
    return "pending"


@dataclass
class CpuFeatures:
    """Picklable result from the ProcessPool (M3). No CUDA involved."""
    path: str
    mtime: float
    size: int
    probe: Probe
    content_hash: str
    audio_fp: np.ndarray          # uint32 (C1). Empty in Pass-1: the matching fingerprint is
                                  # computed ON-DEMAND in Pass-2 only for candidate pairs.
    scene_cuts: np.ndarray
    lang_detected: str | None
    cam_score_partial: float      # cam portion that doesn't require decoded frames
    audio_coverage: float | None  # None = deferred (ensured on-demand); else whole-file coverage


def extract_cpu_features(path: str, independent_scenes: bool = False) -> CpuFeatures:
    """M3: all CPU/IO-bound work. Safe to run in a forked worker.
    Mode B (default): does NOT detect scenes here (derived from embeddings in the
    main process) -> avoids the expensive decode. Mode A (independent_scenes): ffmpeg by pixels.

    Audio: computes only the CHEAP whole-file coverage here (seek-sampled, ~44x less I/O than a
    full fingerprint). The matching fingerprint is computed ON-DEMAND in Pass-2, and only for
    candidate pairs -> most files (unique movies) never pay for it. A file with no audio stream
    -> coverage 0.0 (flagged), so the user never keeps a silent copy by mistake."""
    st = os.stat(path)
    probe = ffprobe(path)
    cuts = detect_scene_cuts(path) if independent_scenes else np.empty(0, dtype=np.float32)
    return CpuFeatures(
        path=path, mtime=st.st_mtime, size=st.st_size,
        probe=probe, content_hash=content_hash(path),
        audio_fp=np.empty(0, dtype=np.uint32),       # on-demand in Pass-2 (candidate pairs only)
        scene_cuts=cuts,
        lang_detected=None,                          # DEFERRED: whisper runs only for cluster
                                                     # members at rank time (rank_cluster) -> most
                                                     # unique files never pay for it. Same output.
        cam_score_partial=cam_score(probe, None),    # portion without frames
        audio_coverage=None,                         # DEFERRED (measured ~37% of Pass-1): whole-file
                                                     # coverage is ensured on-demand for cluster
                                                     # members (Standard) or for ALL files (Deep).
    )


def ensure_audio_coverage(path: str, store: FingerprintStore, duration_s: float,
                          has_audio: bool, n_points: int | None = None,
                          force: bool = False) -> float:
    """ON-DEMAND whole-file audio coverage (muted/truncated-copy signal). Computed-if-missing and
    persisted, mirroring the audio-fp pattern: NULL in the DB = not computed yet. Checks the RAW
    column (not the NULL->1.0 loaded value) so 'already computed as 1.0' and 'not computed' don't
    collapse. Used by rank_cluster (cluster members) and by the Deep depth (all files).

    USER OVERRIDE first ('Mark audio as OK'): a valid override returns 1.0 WITHOUT persisting it —
    files.audio_coverage keeps the measured value so 'restore measured' is just dropping the
    override. This is the pipeline's single chokepoint, so the KEEP muted-check, the color-keep
    guard and the rank evidence all see the override without knowing it exists. Steers KEEP and
    warnings only — audio_coverage never enters decide_tree (§0).

    `n_points`: how many positions to seek-sample; None -> duration-scaled (coverage_points, one
    probe per ~2 min clamped). The KEEP muted-check (rank_cluster) passes a small value — spotting
    a muted copy needs far fewer probes than precise coverage, and on a spinning HDD each probe is
    a seek (40 points on a 44GB file measured ~28s vs ~3s at 8). Cached, so a value computed once
    (at any granularity) is reused — re-runs never recompute. `force=True` (the UI's '↻ Re-check
    audio') skips the cache and OVERWRITES it with a fresh full-density measurement."""
    if store.has_quality_override(str(path), "audio"):
        return 1.0                                   # user verified it -> clean, but keep the measurement
    if not force:
        row = store.conn.execute("SELECT audio_coverage FROM files WHERE path=?",
                                 (str(path),)).fetchone()
        if row is not None and row[0] is not None:
            return float(row[0])                     # already computed -> reuse (incremental)
    cov = scan_audio_coverage(path, duration_s, n_points=n_points) if has_audio else 0.0
    store.set_audio_coverage(str(path), cov)
    return cov


def _foreign_path(path: str) -> bool:
    """Is `path` written in the OTHER OS's form (a POSIX '/share/...' seen from Windows, or a Windows
    'M:\\...' / UNC seen from Linux)? Such a donor is the same library re-mounted on another machine and
    cannot be probed from here at all -> it is 'gone' for this host (the M:\\ <-> /share case)."""
    if os.name == "nt":
        return path.startswith("/") and not path.startswith("//")
    return (len(path) >= 3 and path[0].isalpha() and path[1] == ":" and path[2] in "\\/") \
        or path.startswith("\\\\")


def _donor_gone(path: str, exists=os.path.exists) -> bool:
    """Has the donor's file REALLY left (moved / re-mounted) — vs. sitting on an unplugged drive or a
    NAS that is momentarily down? A bare exists() can't tell those apart, and calling an OFFLINE copy
    'moved' would relocate (take over) a real duplicate's record. Same fail-safe guard as
    prune_missing_files: gone only on an ONLINE volume with no disconnected mount above it. A path in
    the other OS's form is gone for this host (see _foreign_path). `exists` is injectable for tests."""
    if _foreign_path(path):
        return True
    return bool(_missing_on_online_volume([path], exists, os.path.isdir, _is_mount))


def record_from_donor(cpu: CpuFeatures, store: FingerprintStore, fv: str):
    """M4 short-circuit: a byte-identical file (same SAMPLED hash AND size — the T0 standard, §0)
    already indexed under the SAME feature_version donates its content-derived features, so a MOVED
    or copied file skips the expensive decode+embed (~seconds -> ~the hash it already paid).
    IDENTITY fields are NOT cloned: path/mtime/size/probe/content_hash come from THIS file's fresh
    CPU features — no stale data can survive the clone. The donor's audio_coverage is re-read RAW
    from the DB because load() folds NULL -> 1.0 ('not computed yet' would become a fake 'complete
    audio' and could mask a muted copy). Fail-open: no donor / unloadable .npy / no embeddings ->
    None, and the caller runs the full analysis."""
    donor_path = store.find_by_hash(cpu.content_hash, fv, size=cpu.size)
    if donor_path is None:
        return None
    # If the donor's OWN file is gone, this is the SAME file moved / re-mounted (M:\ -> /share), not a
    # second copy: rename the record to follow it so ONE record tracks the file (an orphan under the same
    # content_hash+size would be a T0 duplicate of itself). Same when the donor path still exists but IS
    # this very file (two live mounts of one share, a hard link). A real duplicate — a different file on
    # disk, or one on an OFFLINE volume (_donor_gone is fail-safe) — is left as-is and cloned below.
    # §0-safe: gated on the byte identity (content_hash+size), not the path.
    if donor_path != cpu.path and (_donor_gone(donor_path)
                                   or same_physical_file(donor_path, cpu.path)):
        store.relocate_path(donor_path, cpu.path)
        donor_path = cpu.path
    try:
        donor = store.load(donor_path, with_embeddings=True)
    except OSError:                                # orphaned/moved .npy -> can't donate embeddings
        return None
    if donor is None or donor.embeddings is None or not donor.embeddings.size:
        return None                                # LITE/degenerate donor -> full analysis
    raw_cov = store.conn.execute("SELECT audio_coverage FROM files WHERE path=?",
                                 (donor_path,)).fetchone()
    quality = replace(donor.quality,
                      audio_coverage=(raw_cov[0] if raw_cov is not None else None))
    return replace(donor, path=cpu.path, mtime=cpu.mtime, size=cpu.size,
                   probe=cpu.probe, content_hash=cpu.content_hash, quality=quality)


def build_record(cpu: CpuFeatures, emb: np.ndarray, times: np.ndarray, color: ColorStats,
                 embedder: Embedder, th: Thresholds, independent_scenes: bool = False) -> Record:
    """Combines CPU features + GPU embeddings into a Record. In mode B derives scene cuts
    from embeddings using the REAL keyframe timestamps (`times`). `color` is measured from the
    same decoded keyframes (reused) -> helps pick the KEEP / flag color divergence."""
    # No keyframes decoded -> empty embedding. Surface the file as a PROBLEM (Pass-1's caller catches
    # this and calls save_problem -> it shows in the Problems tab) instead of persisting a useless
    # record with a degenerate/empty global_vec: that record neither reflects the file's real status
    # nor can be matched (and would crash faiss' coarse query). §2 skip-and-report.
    if emb is None or getattr(emb, "size", 0) == 0:
        raise RuntimeError("no decodable video frames — cannot compute an embedding")
    quality = Quality(lang_detected=cpu.lang_detected, cam_score=cpu.cam_score_partial,
                      audio_coverage=cpu.audio_coverage,   # cheap whole-file coverage (Pass-1)
                      color=color)
    cuts = cpu.scene_cuts if independent_scenes else scene_cuts_from_embeddings(emb, times)
    return Record(
        path=cpu.path, mtime=cpu.mtime, size=cpu.size,
        probe=cpu.probe, content_hash=cpu.content_hash,
        global_vec=global_descriptor(emb),
        window_vecs=window_descriptors(emb, th.n_window_vecs),   # A2
        embeddings=emb, audio_fp=cpu.audio_fp, scene_cuts=cuts,
        frame_times=np.asarray(times, dtype=np.float32),         # per-frame ts (align by time)
        quality=quality,
    )


def extract_gpu_features(path: str, probe: Probe, embedder: Embedder,
                         th: Thresholds) -> tuple[np.ndarray, np.ndarray, ColorStats]:
    """M3: decode keyframes (NVDEC) + embed. MAIN process ONLY. Returns (emb fp16 [N,D],
    timestamps[N] s, color stats). Adaptive sampling (demux vs seek) by file size, from config.
    Color stats are measured from the same decoded frames (reused, no extra decode)."""
    frames, times, color = decode_frames(path, seek_threshold_bytes=th.seek_threshold_bytes,
                                         seek_n=th.seek_n, height=probe.height or 0,
                                         decode_timeout_s=th.decode_timeout_s)  # 8K -> seek
    maybe_emit_viz(path, frames)                      # live-view (only if the panel is open)
    return embedder.encode(frames), times, color      # [N, D] L2-norm fp16, ts[N], color


# --------------------------------------------------------------------------- live-view ("what the AI sees")
# DaVinci-style: per video, emit a SAMPLED SEQUENCE of its keyframes (a burst) so the UI can play it
# back as the model processes it. Everything is in RAM — JPEG is encoded in-memory (cv2.imencode) and
# sent inline as base64 over stdout; NO image files are written. Reuses the frames already decoded
# (no extra decode/disk), on a background thread, on-demand (only while the panel is open). Cosmetic
# (§0): never affects a verdict, and wrapped so it can never break a scan.
_VIZ_LAST = [0.0]              # last burst time (rate bound); a list so the closure can mutate it
_VIZ_MIN_INTERVAL = 0.4        # min seconds between bursts -> bounds pipe traffic if videos are tiny
_VIZ_FRAMES_PER_BURST = 36     # keyframes sampled per video (the UI plays them at ~12 fps)


def maybe_emit_viz(path: str, frames) -> None:
    """Emit a short playback burst of the current video's keyframes if the live-view panel is open."""
    try:
        from dupdetect.runtime import viz_enabled
        n = 0 if frames is None else len(frames)
        if n == 0 or not viz_enabled():
            return
        now = time.time()
        if now - _VIZ_LAST[0] < _VIZ_MIN_INTERVAL:
            return
        _VIZ_LAST[0] = now
        k = min(_VIZ_FRAMES_PER_BURST, n)
        idx = np.linspace(0, n - 1, k).round().astype(int)       # evenly spaced across the video
        sel = frames[idx] if hasattr(frames, "dim") else np.asarray(frames)[idx]
        rgb = _frames_to_rgb_uint8(sel)                          # GPU->CPU + de-normalize (one batched op)
        threading.Thread(target=_emit_viz_burst, args=(os.path.basename(path), rgb),
                         daemon=True).start()
    except Exception:                                  # noqa: BLE001 — never let the live-view break a scan
        pass


def _frames_to_rgb_uint8(batch) -> np.ndarray:
    """Recover viewable [K,H,W,3] uint8 RGB from the MODEL INPUT. decode_frames yields an
    ImageNet-normalized CHW batch ([K,3,224,224], usually CUDA) -> undo (x·std+mean)·255 so the panel
    shows what the model actually ingests; a raw numpy [K,H,W,3] uint8 batch is returned as-is."""
    if hasattr(batch, "dim"):                          # torch tensor (the real decode_frames output)
        import torch
        mean = torch.tensor(DINOV2_MEAN, device=batch.device).view(1, 3, 1, 1)
        std = torch.tensor(DINOV2_STD, device=batch.device).view(1, 3, 1, 1)
        img = (batch.float() * std + mean).clamp(0, 1).mul(255).round().byte()   # [K,3,H,W]
        return img.permute(0, 2, 3, 1).contiguous().cpu().numpy()                # [K,H,W,3] uint8 RGB
    return np.asarray(batch, dtype=np.uint8)


def _emit_viz_burst(name: str, rgb_batch: np.ndarray) -> None:
    """Encode each frame to JPEG IN RAM and write it inline as a 'VIZ:<base64>|<name>' line. No files."""
    try:
        import cv2
        lines = []
        for frame in rgb_batch:
            h, w = frame.shape[:2]
            tw = 280
            if w > tw:
                frame = cv2.resize(frame, (tw, max(1, int(h * tw / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame[:, :, ::-1],    # RGB -> BGR for correct JPEG colors
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                lines.append("VIZ:" + base64.b64encode(buf.tobytes()).decode("ascii") + "|" + name)
        if lines:
            sys.stdout.write("\n".join(lines) + "\n")            # one write -> frames stay contiguous
            sys.stdout.flush()
    except Exception:                                  # noqa: BLE001 cosmetic only
        pass


def analyze_file(path: str, store: FingerprintStore, embedder: Embedder,
                 th: Thresholds, force: bool = False,
                 independent_scenes: bool = False) -> Record:
    """Single-file path (watcher). Incremental + short-circuit by hash (M4: a byte-identical file
    already indexed — a MOVE/copy — donates its features, skipping the decode+embed)."""
    st = os.stat(path)
    fv = feature_version(embedder, independent_scenes,
                         audio_fp_cap_s=th.audio_fp_cap_s, audio_fp_cap_above_s=th.audio_fp_cap_above_s)
    if not force and store.has_fresh(path, st, fv):
        cached = store.load(path, with_embeddings=True)
        if cached is not None:
            return cached

    cpu = extract_cpu_features(path, independent_scenes=independent_scenes)
    rec = record_from_donor(cpu, store, fv)        # M4: moved/copied byte-identical file
    if rec is None:
        emb, times, color = extract_gpu_features(path, cpu.probe, embedder, th)  # keyframes NVDEC
        rec = build_record(cpu, emb, times, color, embedder, th, independent_scenes)
    store.save(rec, feature_version=fv)
    return rec
