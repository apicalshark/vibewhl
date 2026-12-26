"""Tests for Phase 3 AudioAnalyzer, Session report.json, and CLI analyze command."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer
from vibewhl.core import AudioAnalysisReport, AudioAnalyzer, analyze_audio


def _sine(
    freq_hz: float, duration_sec: float, amp: float = 0.25, *, pan: float = 0.0
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    angle = (pan + 1.0) * 0.25 * np.pi
    gl = float(np.cos(angle) * np.sqrt(2.0))
    gr = float(np.sin(angle) * np.sqrt(2.0))
    return AudioBuffer(np.vstack([wave * gl, wave * gr]).astype(np.float32))


def test_analyze_audio_loudness_dynamics_stereo_spectral_and_determinism() -> None:
    buf = _sine(1000.0, 4.0, amp=0.25)
    r1 = analyze_audio(buf)
    r2 = AudioAnalyzer().analyze(buf)
    assert isinstance(r1, AudioAnalysisReport)
    assert r1.to_dict() == r2.to_dict()

    # Loudness & dynamics for a steady 1 kHz sine at amp=0.25 (-12.04 dBFS peak, -15.05 dBFS RMS)
    assert np.isfinite(r1.integrated_lufs)
    assert -20.0 < r1.integrated_lufs < -10.0
    assert r1.short_term_lufs_max >= r1.short_term_lufs_min
    assert len(r1.short_term_lufs_curve) > 5
    assert r1.momentary_lufs_max >= r1.short_term_lufs_max - 1.0
    # Tech 3342 LRA appends 1.5 s of silence: a constant tone decays through the 3 s
    # short-term window at the end, so LRA is ~2.3 LU (pyloudnorm agrees), not 0.
    assert r1.lra_lu == pytest.approx(2.34, abs=0.6)
    assert r1.sample_peak_dbfs == pytest.approx(-12.04, abs=0.15)
    assert r1.true_peak_dbtp == pytest.approx(-12.04, abs=0.25)
    assert r1.rms_dbfs == pytest.approx(-15.05, abs=0.15)
    assert r1.crest_factor_db == pytest.approx(3.01, abs=0.15)

    # Mono-centered stereo metrics
    assert r1.phase_correlation == pytest.approx(1.0, abs=1e-4)
    assert r1.side_to_mid_ratio_db < -60.0

    # Spectral metrics: 1 kHz sits in "mid" band (500-2000 Hz)
    assert set(r1.band_energy_db.keys()) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }
    assert r1.band_energy_db["mid"] > r1.band_energy_db["sub"] + 25.0
    assert r1.band_energy_db["mid"] > r1.band_energy_db["air"] + 25.0
    assert r1.spectral_centroid_hz == pytest.approx(1000.0, abs=50.0)
    assert np.isfinite(r1.spectral_tilt_db_per_oct)
    assert np.isfinite(r1.harshness_index_db)

    # Clean signal: zero artifacts
    assert r1.dc_offset_max < 1e-4
    assert r1.has_nan_or_inf is False
    assert r1.click_count == 0
    assert r1.is_silent is False
    assert r1.trailing_silence_sec < 0.05

    # JSON serialization round-trip is valid JSON
    parsed = json.loads(r1.to_json())
    assert parsed["sample_rate"] == SAMPLE_RATE
    assert "Audio Analysis" in r1.summary_text()


def test_analyze_audio_stereo_sub_bass_and_phase_correlation() -> None:
    # Anti-phase 60 Hz sub-bass should report correlation ~ -1.0 and wide sub_bass_stereo_width
    base = _sine(60.0, 2.0, amp=0.3)
    anti = AudioBuffer(np.vstack([base.data[0], -base.data[1]]))
    rep = analyze_audio(anti)
    assert rep.phase_correlation == pytest.approx(-1.0, abs=1e-3)
    assert rep.side_to_mid_ratio_db > 40.0
    assert rep.sub_bass_stereo_width > 0.9


def test_analyze_audio_artifact_detectors() -> None:
    # 1. DC offset
    buf_dc = AudioBuffer(_sine(220.0, 1.0, amp=0.2).data + np.float32(0.15))
    rep_dc = analyze_audio(buf_dc)
    assert rep_dc.dc_offset_max == pytest.approx(0.15, abs=0.01)

    # 2. Injected single-sample click
    click_arr = _sine(220.0, 1.0, amp=0.15).data.copy()
    click_arr[0, SAMPLE_RATE // 2] += 0.85
    buf_click = AudioBuffer(click_arr)
    rep_click = analyze_audio(buf_click)
    assert rep_click.max_sample_jump > 0.7
    assert rep_click.click_count >= 1

    # 3. NaN / Inf detection without crashing (defensive sanitizer on synthetic corrupted buffer)
    buf_nan = _sine(220.0, 0.5, amp=0.2)
    nan_arr = buf_nan.data.copy()
    nan_arr[1, 100] = np.nan
    object.__setattr__(buf_nan, "_data", nan_arr)
    rep_nan = analyze_audio(buf_nan)
    assert rep_nan.has_nan_or_inf is True

    # 4. Silence and tail length detection
    tone = _sine(440.0, 0.5, amp=0.2)
    padded = AudioBuffer(
        np.hstack(
            [
                np.zeros((2, SAMPLE_RATE // 2), dtype=np.float32),
                tone.data,
                np.zeros((2, SAMPLE_RATE), dtype=np.float32),
            ]
        )
    )
    rep_pad = analyze_audio(padded)
    assert rep_pad.leading_silence_sec == pytest.approx(0.5, abs=0.02)
    assert rep_pad.trailing_silence_sec == pytest.approx(1.0, abs=0.02)
    assert rep_pad.is_silent is False

    rep_sil = analyze_audio(AudioBuffer.silence(SAMPLE_RATE))
    assert rep_sil.is_silent is True


def test_analyze_audio_performance_faster_than_realtime_for_10s_clip() -> None:
    rng = np.random.default_rng(123)
    n = 10 * SAMPLE_RATE
    data = (0.15 * rng.standard_normal((2, n))).astype(np.float32)
    buf = AudioBuffer(data)
    # Warm-up (lazy imports / FFT plan)
    _ = analyze_audio(AudioBuffer(data[:, : SAMPLE_RATE // 2].copy()))
    t0 = time.perf_counter()
    rep = analyze_audio(buf)
    elapsed_sec = time.perf_counter() - t0
    assert np.isfinite(rep.integrated_lufs)
    assert np.isfinite(rep.true_peak_dbtp)
    assert np.isfinite(rep.spectral_centroid_hz)
    # Load-resilient bound: analyzing a 10s clip must remain well faster than real-time
    assert elapsed_sec < buf.duration_seconds * 0.5, (
        f"analyze_audio(10s) took {elapsed_sec:.2f}s (limit: {buf.duration_seconds * 0.5:.1f}s)"
    )


def test_true_peak_8x_consistency_across_master_session_and_analyzer(tmp_path) -> None:
    from vibewhl import FXChain, Session, measure_true_peak_dbtp

    sess = Session(bpm=120.0, bars=1, title="tp8x_consistency")
    dur = sess.timeline.bars_to_seconds(1)
    # High-frequency signal where 4x and 8x oversampling can differ
    sess.add_track("hf", audio=_sine(11000.0, dur, amp=0.5))
    post_fx = FXChain().gain(3.0)
    bundle = sess.render(
        tmp_path / "out",
        target_lufs=-12.0,
        ceiling_dbtp=-1.0,
        post_master_fx=post_fx,
        write_report=True,
    )
    assert bundle.report is not None
    tp_8x = measure_true_peak_dbtp(bundle.mix, oversample=8, quality="VHQ")
    tp_default = measure_true_peak_dbtp(bundle.mix)
    assert tp_default == pytest.approx(tp_8x, abs=1e-9)
    assert bundle.report.true_peak_dbtp == pytest.approx(tp_8x, abs=1e-9)
    assert tp_8x <= -1.0 + 1e-6


def test_session_render_write_report_and_cli_analyze(tmp_path) -> None:
    from typer.testing import CliRunner

    from vibewhl import Session
    from vibewhl.cli import app

    sess = Session(bpm=120.0, bars=2, title="report_test")
    dur = sess.timeline.bars_to_seconds(2)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))
    bundle = sess.render(tmp_path / "out", target_lufs=-14.0, write_report=True)

    assert bundle.report is not None
    assert bundle.report_path == tmp_path / "out" / "report.json"
    assert bundle.report_path.exists()
    data = json.loads(bundle.report_path.read_text(encoding="utf-8"))
    assert data["integrated_lufs"] == pytest.approx(-14.0, abs=0.5)
    assert data["true_peak_dbtp"] <= -0.95

    runner = CliRunner()
    res_text = runner.invoke(app, ["analyze", str(bundle.mix_path)])
    assert res_text.exit_code == 0, res_text.output
    assert "Audio Analysis" in res_text.output
    assert "LUFS" in res_text.output

    out_json = tmp_path / "cli_report.json"
    res_json = runner.invoke(
        app, ["analyze", str(bundle.mix_path), "--json", "--output", str(out_json)]
    )
    assert res_json.exit_code == 0, res_json.output
    parsed = json.loads(res_json.output)
    assert parsed["ok"] is True
    assert parsed["sample_rate"] == SAMPLE_RATE
    assert json.loads(out_json.read_text(encoding="utf-8")) == {
        k: v for k, v in parsed.items() if k != "ok"
    }
