"""Integration tests for the match() orchestration with heavy leaves STUBBED OUT.

Does not run real features/align/retrieval (still NotImplementedError, no GPU).
Validates the WIRING touched by the fixes:
  - C2: pair dedup shared ACROSS calls (no re-aligning (A,B) in both match(A) and match(B))
  - the tree receives the correct signals and filters out DIFFERENT pairs
  - offset (C3) travels in the Result

Trick: each record embeds an integer id in audio_fp/scene_cuts, and the fake
cache also returns it, so align_* stubs can return a canonical result per pair.
"""
from __future__ import annotations

import numpy as np
import pytest

from dupdetect.config import load_thresholds
from dupdetect.match import matcher
from dupdetect.models import AlignResult, Probe, Quality, Record, Verdict
from dupdetect.store import FingerprintStore

FV = "test|v1"
IDS = {"/A.mkv": 0, "/B.mkv": 1, "/C.mkv": 2}

# Canonical signals per unordered pair (frozenset of ids):
#   A,B -> T1 (strong audio+video) ; any pair with C -> nothing aligns (DIFFERENT)
CANNED = {
    frozenset({0, 1}): dict(
        audio=AlignResult(0.9),
        video=AlignResult(0.9, offset=45.0, coverage=0.9),
        scenes=AlignResult(0.5),
    ),
}


def _rec(path: str) -> Record:
    i = IDS[path]
    return Record(
        path=path, mtime=0.0, size=100,
        probe=Probe(duration_s=7000.0, width=1920, height=1080, vcodec="h264",
                    bitrate_kbps=8000, audio_tracks=[]),
        content_hash="h_" + path,
        global_vec=np.zeros(8, np.float32),
        window_vecs=np.zeros((4, 8), np.float32),
        embeddings=np.zeros((2, 8), np.float16),
        audio_fp=np.array([i], np.uint32),     # id embedded for the stub
        scene_cuts=np.array([float(i)], np.float32),
        quality=Quality(),
    )


class _FakeCache:
    """A1 stub: returns [id] as the 'embedding' so the align_video stub can identify the pair."""
    def get(self, path: str):
        return np.array([float(IDS[path])], np.float32)


def _canned(ka: int, kb: int):
    return CANNED.get(frozenset({ka, kb}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    store = FingerprintStore(tmp_path / "t.sqlite")
    for p in IDS:
        store.save(_rec(p), feature_version=FV)

    # candidates: all-vs-all, no FAISS
    monkeypatch.setattr(matcher, "candidate_paths",
                        lambda rec, store, index, th: {p for p in IDS if p != rec.path})

    def fake_audio(fa, fb, **k):
        c = _canned(int(fa[0]), int(fb[0]));  return c["audio"] if c else AlignResult(0.0)

    def fake_video(ea, eb, **k):
        c = _canned(int(ea[0]), int(eb[0]));  return c["video"] if c else AlignResult(0.0)

    def fake_scenes(ca, cb, **k):
        c = _canned(int(ca[0]), int(cb[0]));  return c["scenes"] if c else AlignResult(0.0)

    monkeypatch.setattr(matcher, "align_audio", fake_audio)
    monkeypatch.setattr(matcher, "align_video", fake_video)
    monkeypatch.setattr(matcher, "align_scenes", fake_scenes)

    th = load_thresholds()
    yield store, th, _FakeCache()
    store.close()


def test_match_detects_dup_and_filters_different(env):
    store, th, cache = env
    a = store.load("/A.mkv", with_embeddings=False)
    res = matcher.match(a, store, index=None, th=th, cache=cache)
    # only B (T1 CERTAIN); C is filtered out as DIFFERENT
    assert [r.candidate_path for r in res] == ["/B.mkv"]
    assert res[0].verdict == Verdict.CERTAIN
    assert res[0].video.offset == 45.0          # C3: offset travels in the Result


def test_lazy_audio_skips_fingerprint_for_video_weak_pairs(env, monkeypatch):
    """LAZY AUDIO (§1): audio is aligned ONLY when the video warrants it (T1/T2 zone). match(A)
    sees B (strong video -> audio consulted) and C (weak video -> audio MUST be skipped), so
    align_audio is called exactly once. This is what spares unique films the whole-file audio
    decode (the Pass-2 bottleneck). Verdicts are unchanged (see test_match_detects_dup...)."""
    store, th, cache = env
    calls: list = []
    real_fake = matcher.align_audio                       # the env stub

    def counting_audio(fa, fb, **k):
        calls.append((int(fa[0]), int(fb[0])))
        return real_fake(fa, fb, **k)
    monkeypatch.setattr(matcher, "align_audio", counting_audio)

    a = store.load("/A.mkv", with_embeddings=False)
    res = matcher.match(a, store, index=None, th=th, cache=cache)
    assert [r.candidate_path for r in res] == ["/B.mkv"]  # verdict unchanged
    assert calls == [(0, 1)]                              # only the strong A,B pair; A,C skipped


def test_drain_pairs_bounded_consumes_all_and_filters_none(monkeypatch):
    """The bounded-window pool drain (§2 progress + O(workers) memory): every pair is submitted and
    consumed even when the window (4*workers) is smaller than the pair count, and None results
    (DIFFERENT) are filtered out — mirroring the eager list path. Uses a synchronous fake pool so the
    logic is tested without real multiprocessing."""
    from concurrent.futures import Future

    from dupdetect.match import matcher

    class _FakePool:                                      # runs the task inline, returns a done Future
        def submit(self, fn, arg):
            f = Future(); f.set_result(fn(arg)); return f

    # stub the worker: "skip" pairs -> None (DIFFERENT), the rest echo the pair as a row
    monkeypatch.setattr(matcher, "_pass2_pair",
                        lambda pr: None if pr[0] == "skip" else ("row", pr))
    pairs = [(f"a{i}", f"b{i}") for i in range(10)] + [("skip", "x"), ("skip", "y")]
    out = list(matcher._drain_pairs_bounded(_FakePool(), pairs, workers=2, progress=False))
    # yields (pair, row) for EVERY pair (row None for "skip"); the caller filters/records.
    assert len(out) == 12                                 # all 12 pairs reported
    assert {pr for pr, _row in out} == set(pairs)         # all consumed, any order
    rows = [pr for pr, row in out if row is not None]
    assert set(rows) == {(f"a{i}", f"b{i}") for i in range(10)}   # 10 real, 2 "skip" -> None


def test_drain_pairs_bounded_survives_a_failing_pair(monkeypatch):
    """§2 skip-and-report: one pair whose worker raises (a truncated .npy -> ValueError) must NOT abort
    the whole Pass-2. It comes back as UNVERIFIED (no verdict) and every other pair still completes."""
    from concurrent.futures import Future

    class _FakePool:
        def submit(self, fn, arg):
            f = Future()
            try:
                f.set_result(fn(arg))
            except Exception as e:                        # noqa: BLE001 — mirror a real pool
                f.set_exception(e)
            return f

    def _worker(pr):
        if pr[0] == "bad":
            raise ValueError("cannot reshape array (truncated .npy)")
        return ("row", pr)
    monkeypatch.setattr(matcher, "_pass2_pair", _worker)
    pairs = [("bad", "x")] + [(f"a{i}", f"b{i}") for i in range(5)]
    out = dict(matcher._drain_pairs_bounded(_FakePool(), pairs, workers=1, progress=False))
    assert out[("bad", "x")] == matcher._UNVERIFIED
    assert all(out[(f"a{i}", f"b{i}")] == ("row", (f"a{i}", f"b{i}")) for i in range(5))


def test_parallel_pass2_ledgers_only_decided_and_persistable_pairs(tmp_path, monkeypatch):
    """The incremental ledger must hold only pairs that were really DECIDED and persisted. An
    UNVERIFIED pair (records unloadable / worker error) and a pair the caller can't persist (an endpoint
    briefly gone, e.g. the NAS dropped) are neither ledgered nor stale-deleted -> the next scan retries
    them instead of losing the duplicate edge forever. A real DIFFERENT still drops its stale row."""
    store = FingerprintStore(tmp_path / "l.sqlite")
    for a, b in (("/a", "/b"), ("/c", "/d")):
        store.save_match(a, b, "CERTAIN", 0.99, "T1")
    canned = [(("/a", "/b"), matcher._UNVERIFIED),        # unverified: keep row, don't ledger
              (("/c", "/d"), None),                         # DIFFERENT: drop stale row, ledger
              (("/e", "/f"), ("/e", "/f", "CERTAIN")),      # endpoint gone: don't yield / ledger
              (("/g", "/h"), ("/g", "/h", "CERTAIN"))]      # normal match: yield + ledger

    class _NoPool:
        def __init__(self, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(matcher, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(matcher, "_enumerate_pairs", lambda *a, **k: [pr for pr, _ in canned])
    monkeypatch.setattr(matcher, "_drain_pairs_bounded", lambda *a, **k: iter(canned))
    rows = list(matcher.match_pairs_parallel(
        [], store, None, load_thresholds(), workers=1, fingerprint="fp",
        persistable=lambda a, b: "/f" not in (a, b)))
    assert rows == [("/g", "/h", "CERTAIN")]
    assert store.has_match("/a", "/b")                    # unverified -> row kept
    assert not store.has_match("/c", "/d")                # decided DIFFERENT -> stale row dropped
    ledger = store.evaluated_pairs_load("fp")
    assert ledger == {matcher._pair_hash(("/c", "/d")), matcher._pair_hash(("/g", "/h"))}
    store.close()


def test_match_aligns_in_canonical_order(env, monkeypatch):
    """§0 determinism + correct directional fields: match(B) must align B vs A as (A, B) — the same
    order the parallel worker and save_match use. Aligning in (src, candidate) order stored ad_dir /
    superset_dir against the WRONG file once save_match swapped the paths (KEEP went to the ad copy)."""
    store, th, cache = env
    calls: list = []
    real = matcher.align_video

    def spy(ea, eb, **k):
        calls.append((int(ea[0]), int(eb[0])))
        return real(ea, eb, **k)
    monkeypatch.setattr(matcher, "align_video", spy)
    b = store.load("/B.mkv", with_embeddings=False)
    res = matcher.match(b, store, index=None, th=th, cache=cache)
    assert calls and all(x < y for x, y in calls)         # always (canonical a, canonical b)
    assert [r.candidate_path for r in res] == ["/A.mkv"]  # the caller still gets the OTHER file
    assert res[0].video.offset == 45.0                    # canonical-relative (a=/A, b=/B)


def test_match_deletes_stale_row_when_pair_redecides_different(env):
    """Sequential Pass-2 (watcher, small scans) must self-clean like the parallel path: a pair that now
    decides DIFFERENT drops its old duplicate row, else it keeps fusing a cluster forever."""
    store, th, cache = env
    store.save_match("/A.mkv", "/C.mkv", "CERTAIN", 0.99, "T1 (stale, pre-threshold-change)")
    a = store.load("/A.mkv", with_embeddings=False)
    matcher.match(a, store, index=None, th=th, cache=cache)
    assert not store.has_match("/A.mkv", "/C.mkv")
    assert store.has_match("/A.mkv", "/B.mkv") is False   # match() itself doesn't persist matches


def _hardlinked(tmp_path):
    """One physical file under two paths (like one NAS file via M:\\ and \\\\nas\\share)."""
    import os
    p1 = tmp_path / "one.mkv"; p1.write_bytes(b"same bytes")
    p2 = tmp_path / "two.mkv"
    try:
        os.link(p1, p2)
    except (OSError, NotImplementedError):
        pytest.skip("hard links not supported here")
    return str(p1), str(p2)


def test_same_physical_file_is_never_a_duplicate_of_itself(tmp_path, monkeypatch):
    """One file reachable through two paths has identical hash+size, so T0 called it CERTAIN and the
    UI offered to delete 'the copy' — the ONLY copy. Both Pass-2 paths must decide DIFFERENT (and drop
    any stale T0 row) when the two paths are the same physical file."""
    p1, p2 = _hardlinked(tmp_path)
    store = FingerprintStore(tmp_path / "s.sqlite")
    for p in (p1, p2):
        store.save(_donor_rec(p), feature_version=FV)
    store.save_match(p1, p2, "CERTAIN", 1.0, "T0 (stale)")
    th = load_thresholds()
    monkeypatch.setattr(matcher, "candidate_paths", lambda rec, s, i, t: {p2} if rec.path == p1 else {p1})
    rec = store.load(p1, with_embeddings=False)
    assert matcher.match(rec, store, index=None, th=th, cache=_FakeCache()) == []
    assert not store.has_match(p1, p2)
    monkeypatch.setattr(matcher, "_PW", {"store": store, "th": th})
    assert matcher._pass2_pair(tuple(sorted((p1, p2)))) is None     # parallel worker: DIFFERENT
    store.close()


def test_shared_seen_prevents_double_evaluation(env):
    """C2: with a shared `seen` set, pair (A,B) is evaluated in match(A) and NOT
    re-evaluated in match(B). Without sharing, match(B) would return A."""
    store, th, cache = env
    a = store.load("/A.mkv", with_embeddings=False)
    b = store.load("/B.mkv", with_embeddings=False)

    shared: set[tuple[str, str]] = set()
    ra = matcher.match(a, store, index=None, th=th, cache=cache, seen=shared)
    rb = matcher.match(b, store, index=None, th=th, cache=cache, seen=shared)
    assert [r.candidate_path for r in ra] == ["/B.mkv"]
    assert rb == []                              # (A,B) already evaluated -> not repeated

    # counter-check: without shared seen, match(B) does see A
    rb_solo = matcher.match(b, store, index=None, th=th, cache=cache)
    assert [r.candidate_path for r in rb_solo] == ["/A.mkv"]


def test_pass2_load_safe_tolerates_missing_npy(tmp_path):
    """Regression (real DB exposed it): the parallel Pass-2 worker loads embeddings directly; a
    missing/moved .npy must NOT crash it -> _load_safe falls back to a record with empty
    embeddings (video contributes 0; audio/scenes still decide), like the sequential cache path."""
    import numpy as np

    from dupdetect.match.matcher import _load_safe
    from dupdetect.models import Probe, Quality, Record
    from dupdetect.store import FingerprintStore
    s = FingerprintStore(tmp_path / "t.sqlite")
    rec = Record(path="/x.mkv", mtime=1.0, size=10,
                 probe=Probe(duration_s=100.0, width=1920, height=1080, vcodec="h264",
                             bitrate_kbps=8000, audio_tracks=[]),
                 content_hash="h", global_vec=np.random.rand(8).astype(np.float32),
                 window_vecs=np.random.rand(4, 8).astype(np.float32),
                 embeddings=np.random.rand(5, 8).astype(np.float32),
                 audio_fp=np.zeros(1, np.uint32), scene_cuts=np.zeros(1, np.float32),
                 quality=Quality())
    s.save(rec, feature_version="fv")
    # delete the .npy on disk -> store.load(with_embeddings=True) would raise
    for npy in (tmp_path / "embeddings").glob("*.npy"):
        npy.unlink()
    out = _load_safe(s, "/x.mkv")                     # must NOT raise
    assert out is not None and out.embeddings.size == 0   # fell back to empty embeddings
    s.close()


def test_align_video_pair_empty_embeddings_with_frame_times_no_crash():
    """§2 regression: a missing/orphaned .npy loads as EMPTY embeddings while frame_times still
    come from the DB row (non-empty). _align_video_pair must return a zero AlignResult, not crash
    (resample_to_grid would index an empty array -> IndexError)."""
    import numpy as np

    from dupdetect.config import load_thresholds
    from dupdetect.match.matcher import _align_video_pair, _DictCache
    from dupdetect.models import Probe, Quality, Record

    def _rec(p):
        return Record(path=p, mtime=0.0, size=1, probe=Probe(10.0, 100, 100, "h264", 1000, []),
                      content_hash=p, global_vec=np.zeros(8, np.float32),
                      window_vecs=np.zeros((0, 8), np.float32),
                      embeddings=np.empty((0, 8), np.float16), audio_fp=np.zeros(0, np.uint32),
                      scene_cuts=np.zeros(0, np.float32),
                      frame_times=np.array([0.0, 2.0, 4.0], np.float32), quality=Quality())
    ra, rb = _rec("/a"), _rec("/b")
    cache = _DictCache({"/a": np.empty((0, 0), np.float32), "/b": np.empty((0, 0), np.float32)})
    res = _align_video_pair(ra, rb, cache, load_thresholds())
    assert res.score == 0.0                              # no video signal, no crash


def test_ensure_audio_coverage_is_incremental(tmp_path, monkeypatch):
    """Deferred coverage: computed-if-missing (NULL) then REUSED — running Deep after Standard must
    not recompute. Mirrors the on-demand audio-fp pattern."""
    import numpy as np

    from dupdetect.models import Probe, Quality, Record
    from dupdetect.pipeline import analyze
    from dupdetect.store import FingerprintStore
    s = FingerprintStore(tmp_path / "cov.sqlite")
    rec = Record(path="/v.mkv", mtime=0.0, size=1, probe=Probe(120.0, 1920, 1080, "h264", 5000, []),
                 content_hash="h", global_vec=np.zeros(8, np.float32),
                 window_vecs=np.zeros((0, 8), np.float32), embeddings=np.zeros((0, 8), np.float16),
                 audio_fp=np.zeros(0, np.uint32), scene_cuts=np.zeros(0, np.float32),
                 quality=Quality(audio_coverage=None))      # Standard Pass-1 leaves it NULL
    s.save(rec, feature_version="fv")
    assert s.conn.execute("SELECT audio_coverage FROM files").fetchone()[0] is None
    calls = {"n": 0}
    monkeypatch.setattr(analyze, "scan_audio_coverage",
                        lambda p, d, **k: (calls.__setitem__("n", calls["n"] + 1) or 0.6))
    cov1 = analyze.ensure_audio_coverage("/v.mkv", s, 120.0, has_audio=True)
    cov2 = analyze.ensure_audio_coverage("/v.mkv", s, 120.0, has_audio=True)
    assert cov1 == 0.6 and cov2 == 0.6
    assert calls["n"] == 1                                # computed once, reused after (incremental)
    s.close()


def test_emit_viz_burst_writes_jpeg_markers(capsys):
    """The live-view emits one 'VIZ:<base64 jpeg>|<filename>' line PER frame of the burst (playback);
    every payload is a real in-RAM JPEG (no files written)."""
    import base64

    import numpy as np

    from dupdetect.pipeline.analyze import _emit_viz_burst
    batch = np.random.default_rng(0).integers(0, 255, (5, 120, 160, 3), dtype=np.uint8)
    _emit_viz_burst("movie.mp4", batch)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("VIZ:")]
    assert len(lines) == 5                                # one line per frame -> playback sequence
    for ln in lines:
        b64, name = ln[4:].rsplit("|", 1)
        assert name == "movie.mp4"
        assert base64.b64decode(b64)[:2] == b"\xff\xd8"   # JPEG magic bytes


def test_frames_to_rgb_uint8_denormalizes_real_tensor():
    """Regression: real decode_frames output is an ImageNet-normalized torch BATCH [K,3,H,W], NOT
    numpy uint8 — the live-view must de-normalize it (this was why the panel showed nothing)."""
    import numpy as np
    import torch

    from dupdetect.features.frames import DINOV2_MEAN, DINOV2_STD
    from dupdetect.pipeline.analyze import _frames_to_rgb_uint8
    rgb = np.random.default_rng(0).integers(0, 255, (2, 4, 4, 3), dtype=np.uint8)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
    norm = (x - torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1)) / torch.tensor(DINOV2_STD).view(1, 3, 1, 1)
    out = _frames_to_rgb_uint8(norm)
    assert out.shape == (2, 4, 4, 3) and out.dtype == np.uint8
    assert np.abs(out.astype(int) - rgb.astype(int)).max() <= 1   # recovers the original (± rounding)


def test_maybe_emit_viz_silent_when_panel_closed(capsys, monkeypatch, tmp_path):
    """ON-DEMAND: with no live-view panel open (no signal file), the scan emits NOTHING (zero cost)."""
    import numpy as np

    from dupdetect.pipeline import analyze
    monkeypatch.setenv("DUPDETECT_DATA_DIR", str(tmp_path))   # no viz.on -> disabled
    analyze.maybe_emit_viz("/m.mp4", np.zeros((4, 8, 8, 3), np.uint8))
    assert capsys.readouterr().out == ""


class _FakeTorchEmpty:
    """Reproduces the torch-tensor surface that broke the guard: `.size` is a METHOD (so the old
    numpy-style `e.size == 0` compared a bound method to 0 -> always False), `.numel()` reports 0.
    EmbeddingCache hands back exactly these (CUDA tensors), so the guard must be count-agnostic."""
    def numel(self):
        return 0

    def size(self):
        return (0, 0)


def test_emb_is_empty_handles_torch_size_method():
    """Unit regression: the emptiness guard must treat a torch-like empty tensor as empty even
    though its `.size` is a method, while still working for numpy arrays (int `.size`) and None."""
    import numpy as np

    from dupdetect.match.matcher import _emb_is_empty
    assert _emb_is_empty(_FakeTorchEmpty()) is True      # the bug: `.size == 0` was always False
    assert _emb_is_empty(None) is True
    assert _emb_is_empty(np.empty((0, 8), np.float32)) is True
    assert _emb_is_empty(np.zeros((3, 8), np.float32)) is False


def test_align_video_pair_empty_torch_tensor_no_crash():
    """§2 regression (the real crash): EmbeddingCache returns torch tensors, whose `.size` is a
    METHOD, so an orphaned .npy that loads as an EMPTY CUDA tensor slipped past the guard and
    crashed align_video's matmul (mat1 465x768 @ mat2 0x0). Must skip-and-report, not crash."""
    import numpy as np

    from dupdetect.config import load_thresholds
    from dupdetect.match.matcher import _align_video_pair, _DictCache
    from dupdetect.models import Probe, Quality, Record

    def _rec(p):
        return Record(path=p, mtime=0.0, size=1, probe=Probe(10.0, 100, 100, "h264", 1000, []),
                      content_hash=p, global_vec=np.zeros(8, np.float32),
                      window_vecs=np.zeros((0, 8), np.float32),
                      embeddings=np.empty((0, 8), np.float16), audio_fp=np.zeros(0, np.uint32),
                      scene_cuts=np.zeros(0, np.float32),
                      frame_times=np.array([0.0, 2.0, 4.0], np.float32), quality=Quality())
    ra, rb = _rec("/a"), _rec("/b")
    cache = _DictCache({"/a": _FakeTorchEmpty(), "/b": _FakeTorchEmpty()})
    res = _align_video_pair(ra, rb, cache, load_thresholds())
    assert res.score == 0.0                              # guard catches torch empties -> no matmul


def test_build_record_flags_unembeddable_file():
    """A file with no decodable frames (empty embedding) must RAISE so Pass-1's caller records it as
    a PROBLEM (Problems tab), instead of persisting a useless record with an empty global_vec that
    doesn't reflect the file's real status and would crash the coarse matcher."""
    import numpy as np
    import pytest as _pytest

    from dupdetect.config import load_thresholds
    from dupdetect.models import Probe
    from dupdetect.pipeline.analyze import CpuFeatures, build_record

    cpu = CpuFeatures(path="/x.mp4", mtime=0.0, size=1,
                      probe=Probe(10.0, 100, 100, "h264", 1000, []), content_hash="h",
                      audio_fp=np.empty(0, np.uint32), scene_cuts=np.empty(0, np.float32),
                      lang_detected=None, cam_score_partial=0.0, audio_coverage=None)
    # the guard is the first statement -> times/color/embedder are irrelevant for this case
    with _pytest.raises(RuntimeError, match="no decodable"):
        build_record(cpu, np.zeros((0, 768), np.float16), None, None, None, load_thresholds())


# --------------------------------------------------------------- M4: byte-identical donor clone
def _donor_rec(path: str) -> Record:
    """Full Record with embeddings — the donor a moved/copied byte-identical file clones from."""
    return Record(
        path=path, mtime=1.0, size=4096,
        probe=Probe(duration_s=100.0, width=1920, height=1080, vcodec="h264",
                    bitrate_kbps=5000, audio_tracks=[]),
        content_hash="deadbeef",
        global_vec=np.ones(8, np.float32),
        window_vecs=np.ones((2, 8), np.float32),
        embeddings=np.ones((3, 8), np.float16),
        audio_fp=np.array([1, 2], np.uint32),
        scene_cuts=np.array([1.0], np.float32),
        frame_times=np.array([0.0, 1.0, 2.0], np.float32),
        quality=Quality(),
    )


class _StubEmbedder:
    """Only `feature_version` is consulted on the M4 clone path (no decode/embed happens)."""
    feature_version = "stub|v1"


def _fv(th):
    from dupdetect.pipeline import analyze
    return analyze.feature_version(_StubEmbedder(), False, audio_fp_cap_s=th.audio_fp_cap_s,
                                   audio_fp_cap_above_s=th.audio_fp_cap_above_s)


def test_analyze_file_clones_byte_identical_donor(tmp_path, monkeypatch):
    """M4: a moved/copied byte-identical file (same sampled hash AND size, same feature_version)
    donates its features — the expensive decode+embed is SKIPPED. Identity fields (path/mtime/size)
    are FRESH (no stale data survives the clone), and a donor audio_coverage that was never computed
    (NULL) stays NULL — load() folds NULL->1.0, which must not be persisted as if measured (it could
    mask a muted copy in the KEEP check)."""
    from dupdetect.pipeline import analyze
    store = FingerprintStore(tmp_path / "m4.sqlite")
    th = load_thresholds()
    fv = _fv(th)
    orig = tmp_path / "orig.mkv"; orig.write_bytes(b"x")   # donor PRESENT on disk -> a real copy (clone, not a move)
    donor = _donor_rec(str(orig))
    store.save(donor, feature_version=fv)
    store.conn.execute("UPDATE files SET audio_coverage=NULL WHERE path=?", (donor.path,))
    store.conn.commit()

    moved = tmp_path / "moved.mkv"
    moved.write_bytes(b"x")                                # analyze_file stats it; never decoded
    st = moved.stat()

    def fake_cpu(path, independent_scenes=False):
        return analyze.CpuFeatures(
            path=str(moved), mtime=st.st_mtime, size=donor.size,
            probe=donor.probe, content_hash=donor.content_hash,
            audio_fp=np.empty(0, np.uint32), scene_cuts=np.empty(0, np.float32),
            lang_detected=None, cam_score_partial=0.0, audio_coverage=None)

    monkeypatch.setattr(analyze, "extract_cpu_features", fake_cpu)
    monkeypatch.setattr(analyze, "extract_gpu_features",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("decode must be skipped")))
    rec = analyze.analyze_file(str(moved), store, _StubEmbedder(), th)
    assert rec.path == str(moved) and rec.mtime == st.st_mtime and rec.size == donor.size
    row = store.conn.execute("SELECT size, audio_coverage FROM files WHERE path=?",
                             (str(moved),)).fetchone()
    assert row is not None and row["size"] == donor.size
    assert row["audio_coverage"] is None                   # NULL preserved (not faked to 1.0)
    got = store.load(str(moved), with_embeddings=True)     # the clone got its own .npy
    assert np.allclose(got.embeddings.astype(np.float32), donor.embeddings.astype(np.float32))
    store.close()


def test_record_from_donor_requires_size_and_embeddings(tmp_path):
    """The hash is SAMPLED (head|mid|tail): a same-hash DIFFERENT-size candidate must NOT donate
    (equal size is the T0 identity standard, §0). A LITE donor (no embeddings) can't donate either."""
    from dupdetect.pipeline import analyze
    store = FingerprintStore(tmp_path / "m4b.sqlite")
    th = load_thresholds()
    fv = _fv(th)
    orig = tmp_path / "orig.mkv"; orig.write_bytes(b"x")   # donor PRESENT -> a duplicate gate, not a move
    donor = _donor_rec(str(orig))
    store.save(donor, feature_version=fv)

    def cpu(size):
        return analyze.CpuFeatures(
            path="/lib/copy.mkv", mtime=2.0, size=size, probe=donor.probe,
            content_hash=donor.content_hash, audio_fp=np.empty(0, np.uint32),
            scene_cuts=np.empty(0, np.float32), lang_detected=None,
            cam_score_partial=0.0, audio_coverage=None)

    assert analyze.record_from_donor(cpu(donor.size), store, fv) is not None
    assert analyze.record_from_donor(cpu(donor.size + 1), store, fv) is None   # size mismatch
    # LITE donor: wipe the embeddings pointer -> can't donate
    store.conn.execute("UPDATE files SET emb_path=NULL WHERE path=?", (donor.path,))
    store.conn.commit()
    assert analyze.record_from_donor(cpu(donor.size), store, fv) is None
    store.close()


def test_analyze_file_relocates_moved_donor(tmp_path, monkeypatch):
    """A byte-identical donor whose OWN file is GONE = the SAME file moved / re-mounted (M:\\ -> /share),
    not a second copy: the record RELOCATES to the new path (one record follows the mount) instead of
    leaving an orphan that T0 would flag as a duplicate of itself. Features kept; decode skipped."""
    from dupdetect.pipeline import analyze
    store = FingerprintStore(tmp_path / "reloc.sqlite")
    th = load_thresholds()
    fv = _fv(th)
    donor = _donor_rec("/gone/orig.mkv")                   # never created on disk -> 'moved away'
    store.save(donor, feature_version=fv)
    store.save_match(donor.path, "/other.mkv", "CERTAIN", 0.99, "T1")   # an edge to drop on relocate

    moved = tmp_path / "moved.mkv"; moved.write_bytes(b"x")
    st = moved.stat()

    def fake_cpu(path, independent_scenes=False):
        return analyze.CpuFeatures(
            path=str(moved), mtime=st.st_mtime, size=donor.size, probe=donor.probe,
            content_hash=donor.content_hash, audio_fp=np.empty(0, np.uint32),
            scene_cuts=np.empty(0, np.float32), lang_detected=None,
            cam_score_partial=0.0, audio_coverage=None)

    monkeypatch.setattr(analyze, "extract_cpu_features", fake_cpu)
    monkeypatch.setattr(analyze, "extract_gpu_features",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("decode must be skipped")))
    rec = analyze.analyze_file(str(moved), store, _StubEmbedder(), th)
    assert rec.path == str(moved)
    assert store.load(str(moved), with_embeddings=True) is not None    # the record followed the move
    assert store.load("/gone/orig.mkv") is None                        # no orphan -> no self-duplicate
    assert store.has_match("/gone/orig.mkv", "/other.mkv") is False    # edge dropped -> Pass-2 re-derives
    store.close()


def test_donor_gone_is_fail_safe_for_offline_volumes(tmp_path):
    """A donor on an UNREACHABLE volume (unplugged drive, NAS down) is NOT 'moved': relocating would
    take over a real duplicate's record. Same fail-safe guard as prune_missing_files. A donor deleted
    from an ONLINE volume, or written in the OTHER OS's path form (the M:\\ <-> /share re-mount, not
    probeable here), is gone -> relocate."""
    import os

    from dupdetect.pipeline import analyze
    missing = str(tmp_path / "gone.mkv")
    assert analyze._donor_gone(missing) is True                          # online volume, really gone
    assert analyze._donor_gone(missing, exists=lambda p: False) is False # whole volume offline -> keep
    foreign = "/share/lib/x.mkv" if os.name == "nt" else "M:\\lib\\x.mkv"
    assert analyze._donor_gone(foreign) is True


def test_record_from_donor_relocates_same_physical_file(tmp_path):
    """The donor's path still exists but is the SAME physical file as the new path (two mounts of one
    share): it's not a second copy, so ONE record must follow the path being scanned — cloning would
    make T0 call the file a duplicate of itself."""
    from dupdetect.pipeline import analyze
    p1, p2 = _hardlinked(tmp_path)
    store = FingerprintStore(tmp_path / "r.sqlite")
    th = load_thresholds()
    fv = _fv(th)
    donor = _donor_rec(p1)
    store.save(donor, feature_version=fv)
    cpu = analyze.CpuFeatures(
        path=p2, mtime=2.0, size=donor.size, probe=donor.probe, content_hash=donor.content_hash,
        audio_fp=np.empty(0, np.uint32), scene_cuts=np.empty(0, np.float32), lang_detected=None,
        cam_score_partial=0.0, audio_coverage=None)
    assert analyze.record_from_donor(cpu, store, fv) is not None
    assert store.load(p1) is None                                       # one record, no self-dup
    assert store.load(p2) is not None
    store.close()


# --------------------------------------------------------------- ensure_audio_coverage (override/force)

def test_ensure_audio_coverage_override_short_circuits_without_persisting(tmp_path, monkeypatch):
    """A valid 'audio OK' override returns 1.0 from the pipeline chokepoint WITHOUT running the
    probe and WITHOUT touching the stored measurement (restore = drop the override)."""
    from dupdetect.pipeline import analyze
    store = FingerprintStore(tmp_path / "cov.sqlite")
    f = tmp_path / "m.mkv"
    f.write_bytes(b"x")
    p = str(f)
    store.save(_donor_rec(p), feature_version="fv")
    store.set_audio_coverage(p, 0.2)                     # measured: flagged
    store.set_quality_override(p)
    monkeypatch.setattr(analyze, "scan_audio_coverage",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not probe")))
    assert analyze.ensure_audio_coverage(p, store, 100.0, True) == 1.0
    got = store.conn.execute("SELECT audio_coverage FROM files WHERE path=?", (p,)).fetchone()[0]
    assert got == 0.2                                    # measurement untouched
    store.close()


def test_ensure_audio_coverage_force_overwrites_cache(tmp_path, monkeypatch):
    """force=True (the UI '↻ Re-check audio') skips the cached value and OVERWRITES it with a
    fresh measurement; subsequent calls reuse the new cache."""
    from dupdetect.pipeline import analyze
    store = FingerprintStore(tmp_path / "cov2.sqlite")
    f = tmp_path / "m2.mkv"
    f.write_bytes(b"x")
    p = str(f)
    store.save(_donor_rec(p), feature_version="fv")
    store.set_audio_coverage(p, 0.2)                     # stale v1 false positive
    monkeypatch.setattr(analyze, "scan_audio_coverage", lambda *a, **k: 0.97)
    assert analyze.ensure_audio_coverage(p, store, 100.0, True, force=True) == 0.97
    got = store.conn.execute("SELECT audio_coverage FROM files WHERE path=?", (p,)).fetchone()[0]
    assert got == 0.97                                   # cache overwritten
    monkeypatch.setattr(analyze, "scan_audio_coverage",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("cached")))
    assert analyze.ensure_audio_coverage(p, store, 100.0, True) == 0.97   # reused, no re-probe
    store.close()
