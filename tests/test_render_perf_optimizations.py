"""Tests for render trigger caching, parallel export staging, true-peak reuse, and AudioBuffer fast paths."""

from __future__ import annotations

import json
import shutil
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, FXChain, ModulationRoute, Session
from vibewhl.core import AudioAnalyzer, analyze_audio
from vibewhl.core import analysis as analysis_mod
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.modulation import EnvelopeFollower


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _pulse(duration_sec: float, freq_hz: float = 60.0) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    env = np.exp(-((t % 0.5) * 18.0)).astype(np.float32)
    wave = (0.7 * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def test_audio_buffer_pad_or_trim_preserves_caller_array_and_readonly_zero_copy() -> (
    None
):
    arr = np.full((2, 1024), 0.25, dtype=np.float32)
    buf = AudioBuffer(arr)

    # AudioBuffer is read-only by default while keeping the caller's array writable & isolated
    assert buf.data.flags.writeable is False
    assert arr.flags.writeable is True
    arr[0, 0] = 0.5
    assert buf.data[0, 0] == pytest.approx(0.25)

    # pad_or_trim on same-length immutable buffer is zero-copy
    same_ro = buf.pad_or_trim(1024)
    assert same_ro is buf
    assert np.shares_memory(same_ro.data, buf.data)
    assert same_ro.data.flags.c_contiguous is True
    assert same_ro.data.dtype == np.float32

    # as_readonly() remains an idempotent no-op returning self
    ro = buf.as_readonly()
    assert ro is buf
    assert ro.data.flags.writeable is False

    with pytest.raises(ValueError, match="read-only"):
        same_ro.data[0, 0] = 1.0


def test_audio_buffer_apply_gain_db_catches_float32_overflow() -> None:
    import warnings

    huge = AudioBuffer(np.full((2, 16), 1e35, dtype=np.float32))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="NaN or Inf"):
            huge.apply_gain_db(120.0)
    assert caught == []


def test_audio_buffer_apply_gain_db_overflow_and_nan_emit_no_runtime_warning() -> None:
    huge = AudioBuffer(np.full((2, 16), 1e35, dtype=np.float32))
    unit = AudioBuffer(np.full((2, 16), 0.5, dtype=np.float32))

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="NaN or Inf"):
            huge.apply_gain_db(120.0)
        with pytest.raises(ValueError, match="NaN or Inf"):
            unit.apply_gain_db(800.0)
        with pytest.raises(ValueError, match="NaN or Inf"):
            unit.apply_gain_db(float("nan"))

    runtime_warnings = [w for w in rec if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], (
        f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warnings]}"
    )


def test_audio_buffer_to_frames_channels_view_and_lazy_cache() -> None:
    arr = np.linspace(-0.5, 0.5, 2 * 512, dtype=np.float32).reshape(2, 512)
    buf = AudioBuffer(arr)

    # Zero-copy strided view
    view = buf.to_frames_channels(contiguous=False)
    assert view.shape == (512, 2)
    assert view.dtype == np.float32
    assert np.shares_memory(view, buf.data)

    # Immutable buffer caches contiguous (N, 2) transpose on first call
    fc1 = buf.to_frames_channels()
    fc2 = buf.to_frames_channels()
    assert fc1 is fc2
    assert fc1.flags.c_contiguous is True
    assert fc1.flags.writeable is False

    # Idempotent as_readonly() preserves cached contiguous transpose
    frozen = buf.as_readonly()
    assert frozen is buf
    assert frozen.to_frames_channels() is fc1


def test_audio_buffer_from_trusted_validates_shape_finiteness_and_readonly() -> None:
    raw = np.zeros((2, 256), dtype=np.float32)
    trusted = AudioBuffer._from_trusted(raw)
    assert trusted.shape == (2, 256)
    assert trusted.data.flags.c_contiguous is True
    assert trusted.data.flags.writeable is False

    sil = AudioBuffer.silence(256)
    assert sil.shape == (2, 256)
    assert sil.data.flags.writeable is False

    with pytest.raises(ValueError, match="shape"):
        AudioBuffer._from_trusted(np.zeros((1, 256), dtype=np.float32))

    bad_nan = np.zeros((2, 16), dtype=np.float32)
    bad_nan[0, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        AudioBuffer._from_trusted(bad_nan)

    bad_inf = np.zeros((2, 16), dtype=np.float32)
    bad_inf[1, 7] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        AudioBuffer._from_trusted(bad_inf)


def test_session_render_caches_trigger_track_assemblies(tmp_path: Path) -> None:
    """10-track session with K=4 modulation routes on 'kick' runs _assemble_track_source 10 times."""
    sess = Session(bpm=120.0, bars=2, title="trigger_cache_test")
    dur = sess.timeline.bars_to_seconds(2)

    sess.add_bus("drums")
    sess.add_bus("music")
    sess.add_aux("verb", fx=FXChain().reverb(room_size=0.3, mix=0.2))

    sess.add_track("kick", audio=_pulse(dur, 55.0), bus="drums")
    for idx in range(1, 10):
        name = f"track_{idx}"
        bus = "drums" if idx < 3 else "music"
        sess.add_track(name, audio=_sine(110.0 * idx, dur, amp=0.12), bus=bus)

    # K=4 envelope-follower modulation routes all triggered by "kick"
    for idx in range(1, 5):
        sess.modulations.append(
            ModulationRoute(
                target=f"track:track_{idx}.gain_db",
                source=EnvelopeFollower(attack_ms=5.0, release_ms=80.0),
                trigger="kick",
                depth=-4.0,
                mode="add",
            )
        )

    calls: list[str] = []
    orig_assemble = Session._assemble_track_source

    def wrapped_assemble(
        self: Session,
        track: Any,
        tl: Any,
        total: int,
        param_curves: Any = None,
    ) -> AudioBuffer:
        calls.append(track.name)
        return orig_assemble(self, track, tl, total, param_curves)

    # Run with caching enabled
    sess._assemble_track_source = wrapped_assemble.__get__(sess, Session)  # type: ignore[method-assign]
    bundle_cached = sess.render(tmp_path / "cached", target_lufs=-14.0)

    assert len(calls) == 10, (
        f"Expected 10 track assemblies (1 for kick + 9 others), got {len(calls)}: {calls}"
    )
    assert calls.count("kick") == 1

    # Compare against uncached _trigger_buffer behavior for bit-identical audio
    orig_trigger = Session._trigger_buffer

    def uncached_trigger(
        self: Session, trigger: Any, total: int, **kwargs: Any
    ) -> AudioBuffer | None:
        return orig_trigger(
            self, trigger, total, tl=kwargs.get("tl"), source_cache=None
        )

    sess._assemble_track_source = orig_assemble.__get__(sess, Session)  # type: ignore[method-assign]
    sess._trigger_buffer = uncached_trigger.__get__(sess, Session)  # type: ignore[method-assign]
    bundle_uncached = sess.render(tmp_path / "uncached", target_lufs=-14.0)

    assert np.array_equal(bundle_cached.mix.data, bundle_uncached.mix.data)
    for stem_name, stem_buf in bundle_cached.stems.items():
        assert np.array_equal(stem_buf.data, bundle_uncached.stems[stem_name].data)


def test_session_render_bypasses_trigger_cache_when_synth_curves_present(
    tmp_path: Path,
) -> None:
    """When a trigger track has synth parameter curves, the main loop must re-assemble with param_curves."""

    class _DummySynth:
        def __init__(self) -> None:
            self.params: dict[str, float] = {"cutoff": 0.5}

        def render(self, *args: Any, **kwargs: Any) -> AudioBuffer:
            return AudioBuffer.silence(0)

    sess = Session(bpm=120.0, bars=1, title="synth_curve_cache_bypass")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("lead", audio=_pulse(dur, 220.0), instrument=_DummySynth())
    sess.add_track("pad", audio=_sine(330.0, dur, amp=0.2))

    # Trigger route referencing "lead"
    sess.modulations.append(
        ModulationRoute(
            target="track:pad.gain_db",
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger="lead",
            depth=-3.0,
            mode="add",
        )
    )
    # Synth parameter curve on "lead" itself
    lane = AutomationLane(points=[AutomationPoint(0.0, 0.2), AutomationPoint(4.0, 0.8)])
    sess.modulations.append(
        ModulationRoute(
            target="track:lead.synth.cutoff",
            source=lane,
            depth=1.0,
            mode="replace",
        )
    )

    seen_calls: list[tuple[str, bool]] = []
    orig_assemble = Session._assemble_track_source

    def wrapped(
        self: Session, track: Any, tl: Any, total: int, param_curves: Any = None
    ) -> AudioBuffer:
        seen_calls.append((track.name, param_curves is not None))
        return orig_assemble(self, track, tl, total, param_curves)

    sess._assemble_track_source = wrapped.__get__(sess, Session)  # type: ignore[method-assign]
    sess.render(tmp_path / "out", target_lufs=-14.0)

    # "lead" assembled once in main loop (param_curves!=None) and once for trigger (param_curves=None)
    lead_calls = [has_curves for name, has_curves in seen_calls if name == "lead"]
    assert sorted(lead_calls) == [False, True]


def test_analyze_audio_skips_true_peak_when_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = _sine(440.0, 1.0, amp=0.25)
    baseline = analyze_audio(buf)

    tp_calls = 0
    orig_tp = analysis_mod.measure_true_peak_dbtp

    def counting_tp(*args: Any, **kwargs: Any) -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(*args, **kwargs)

    monkeypatch.setattr(analysis_mod, "measure_true_peak_dbtp", counting_tp)

    reused = AudioAnalyzer().analyze(buf, true_peak_dbtp=baseline.true_peak_dbtp)
    assert tp_calls == 0
    assert reused.to_dict() == baseline.to_dict()

    # Non-finite buffers must still recompute true peak on sanitized audio
    nan_buf = _sine(440.0, 0.5, amp=0.25)
    nan_arr = nan_buf.data.copy()
    nan_arr[0, 10] = np.nan
    object.__setattr__(nan_buf, "_data", nan_arr)
    rep_nan = analyze_audio(nan_buf, true_peak_dbtp=-1.0)
    assert rep_nan.has_nan_or_inf is True
    assert tp_calls == 1


def test_session_render_skips_analysis_true_peak_without_post_master_fx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tp_calls = 0
    orig_tp = analysis_mod.measure_true_peak_dbtp

    def counting_tp(*args: Any, **kwargs: Any) -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(*args, **kwargs)

    monkeypatch.setattr(analysis_mod, "measure_true_peak_dbtp", counting_tp)

    sess = Session(bpm=120.0, bars=1, title="tp_reuse")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))

    bundle = sess.render(tmp_path / "no_post", target_lufs=-14.0, write_report=True)
    assert tp_calls == 0
    assert bundle.report is not None
    assert bundle.report.true_peak_dbtp <= -1.0 + 1e-6

    # With post_master_fx, MasterPipeline.process_with_true_peak already computes and
    # returns the verified 8x VHQ true peak, so analyze_audio avoids redundant measurement.
    bundle_post = sess.render(
        tmp_path / "with_post",
        target_lufs=-14.0,
        post_master_fx=FXChain().gain(-0.5),
        write_report=True,
    )
    assert tp_calls == 0
    assert bundle_post.report is not None
    assert bundle_post.report.true_peak_dbtp == pytest.approx(
        orig_tp(bundle_post.mix, oversample=8, quality="VHQ"), abs=1e-9
    )


def test_parallel_staging_runs_concurrently_and_rolls_back_on_worker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "render_out"
    sess = Session(bpm=120.0, bars=1, title="parallel_stage_test")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_bus("drums")
    sess.add_bus("music")
    for idx in range(6):
        sess.add_track(
            f"t{idx}",
            audio=_sine(220.0 + 50.0 * idx, dur, amp=0.15),
            bus="drums" if idx < 3 else "music",
        )

    # 1. Successful concurrent export (stems + bus_stems + mix.wav + report.json + optional m4a)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    active = 0
    peak_concurrency = 0
    lock = threading.Lock()
    orig_save_wav = AudioBuffer.save_wav

    def instrumented_save_wav(
        self: AudioBuffer, path: str | Path, subtype: str = "PCM_24"
    ) -> Path:
        nonlocal active, peak_concurrency
        with lock:
            active += 1
            peak_concurrency = max(peak_concurrency, active)
        time.sleep(0.02)
        try:
            return orig_save_wav(self, path, subtype=subtype)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(AudioBuffer, "save_wav", instrumented_save_wav)
    bundle = sess.render(
        out_dir,
        target_lufs=-14.0,
        save_bus_stems=True,
        write_report=True,
        export_m4a=has_ffmpeg,
    )
    assert peak_concurrency >= 2, (
        f"Expected concurrent WAV staging, peak_concurrency={peak_concurrency}"
    )
    assert bundle.mix_path.exists()
    assert bundle.report_path is not None and bundle.report_path.exists()
    assert (out_dir / "bus_stems" / "drums.wav").exists()
    assert (out_dir / "bus_stems" / "music.wav").exists()
    if has_ffmpeg:
        assert bundle.mix_m4a_path is not None and bundle.mix_m4a_path.exists()

    # Record sentinel contents of existing published outputs
    prev_mix_bytes = bundle.mix_path.read_bytes()
    prev_report_text = bundle.report_path.read_text(encoding="utf-8")
    prev_stem_bytes = (out_dir / "stems" / "t0.wav").read_bytes()

    # 2. Worker failure during staging must leave all previous outputs intact
    def failing_save_wav(
        self: AudioBuffer, path: str | Path, subtype: str = "PCM_24"
    ) -> Path:
        if Path(path).name == "t3.wav":
            raise OSError("simulated disk write error")
        return orig_save_wav(self, path, subtype=subtype)

    monkeypatch.setattr(AudioBuffer, "save_wav", failing_save_wav)
    with pytest.raises(OSError, match="simulated disk write error"):
        sess.render(
            out_dir,
            target_lufs=-12.0,
            save_bus_stems=True,
            write_report=True,
            export_m4a=has_ffmpeg,
        )

    assert bundle.mix_path.read_bytes() == prev_mix_bytes
    assert bundle.report_path.read_text(encoding="utf-8") == prev_report_text
    assert (out_dir / "stems" / "t0.wav").read_bytes() == prev_stem_bytes
    # No leftover staging directories or temp mix files
    leftover = [p.name for p in out_dir.iterdir() if p.name.startswith(".")]
    assert leftover == [], f"Leftover temp files after failed staging: {leftover}"

    # Verify report JSON schema matches AudioAnalyzer output
    parsed = json.loads(prev_report_text)
    assert parsed["sample_rate"] == SAMPLE_RATE
    assert "true_peak_dbtp" in parsed
