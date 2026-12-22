"""Tests for Phase 3 AudioAnalyzer, Session report.json, and CLI analyze command."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioAnalysisReport,
    AudioAnalyzer,
    AudioBuffer,
    ReportDiff,
    analyze_audio,
    compare_reports,
)


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.25, *, pan: float = 0.0) -> AudioBuffer:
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
    assert set(r1.band_energy_db.keys()) == {"sub", "bass", "low_mid", "mid", "upper_mid", "air"}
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
    buf_click = _sine(220.0, 1.0, amp=0.15)
    buf_click.data[0, SAMPLE_RATE // 2] += 0.85
    rep_click = analyze_audio(buf_click)
    assert rep_click.max_sample_jump > 0.7
    assert rep_click.click_count >= 1

    # 3. NaN / Inf detection without crashing
    buf_nan = _sine(220.0, 0.5, amp=0.2)
    buf_nan.data[1, 100] = np.nan
    rep_nan = analyze_audio(buf_nan)
    assert rep_nan.has_nan_or_inf is True

    # 4. Silence and tail length detection
    tone = _sine(440.0, 0.5, amp=0.2)
    padded = AudioBuffer(np.hstack([np.zeros((2, SAMPLE_RATE // 2), dtype=np.float32), tone.data, np.zeros((2, SAMPLE_RATE), dtype=np.float32)]))
    rep_pad = analyze_audio(padded)
    assert rep_pad.leading_silence_sec == pytest.approx(0.5, abs=0.02)
    assert rep_pad.trailing_silence_sec == pytest.approx(1.0, abs=0.02)
    assert rep_pad.is_silent is False

    rep_sil = analyze_audio(AudioBuffer.silence(SAMPLE_RATE))
    assert rep_sil.is_silent is True


def test_analyze_audio_performance_under_200ms_for_10s_clip() -> None:
    rng = np.random.default_rng(123)
    n = 10 * SAMPLE_RATE
    data = (0.15 * rng.standard_normal((2, n))).astype(np.float32)
    buf = AudioBuffer(data)
    # Warm-up (lazy imports / FFT plan)
    _ = analyze_audio(AudioBuffer(data[:, : SAMPLE_RATE // 2].copy()))
    t0 = time.perf_counter()
    rep = analyze_audio(buf)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert np.isfinite(rep.integrated_lufs)
    assert elapsed_ms < 200.0, f"analyze_audio(10s) took {elapsed_ms:.1f} ms (limit: 200 ms)"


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
    res_json = runner.invoke(app, ["analyze", str(bundle.mix_path), "--json", "--output", str(out_json)])
    assert res_json.exit_code == 0, res_json.output
    parsed = json.loads(res_json.output)
    assert parsed["sample_rate"] == SAMPLE_RATE
    assert json.loads(out_json.read_text(encoding="utf-8")) == parsed


def test_compact_json_default_and_include_curve_on_180s_buffer() -> None:
    n = 180 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([wave, wave]))

    report = analyze_audio(buf)
    # In-memory curve stays populated at 100 ms hop: (180 - 3) / 0.1 + 1 = 1771
    assert len(report.short_term_lufs_curve) == 1771

    compact_dict = report.to_dict()
    assert "short_term_lufs_curve" not in compact_dict

    compact_json = report.to_json()
    assert len(compact_json.encode("utf-8")) < 2000
    assert "short_term_lufs_curve" not in json.loads(compact_json)

    full_dict = report.to_dict(include_curve=True)
    assert full_dict["short_term_lufs_curve"] == report.short_term_lufs_curve

    full_json = report.to_json(include_curve=True)
    full_parsed = json.loads(full_json)
    assert len(full_parsed["short_term_lufs_curve"]) == 1771
    assert full_parsed["short_term_lufs_curve"] == report.short_term_lufs_curve


def test_session_render_and_cli_analyze_include_curve(tmp_path) -> None:
    from typer.testing import CliRunner

    from vibewhl import Session
    from vibewhl.cli import app

    sess = Session(bpm=120.0, bars=2, title="curve_opt_in")
    dur = sess.timeline.bars_to_seconds(2)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))

    compact_bundle = sess.render(tmp_path / "compact", target_lufs=-14.0, write_report=True)
    assert compact_bundle.report is not None
    assert len(compact_bundle.report.short_term_lufs_curve) > 5
    compact_data = json.loads(compact_bundle.report_path.read_text(encoding="utf-8"))
    assert "short_term_lufs_curve" not in compact_data

    full_bundle = sess.render(
        tmp_path / "full",
        target_lufs=-14.0,
        write_report=True,
        include_curve=True,
    )
    assert full_bundle.report is not None
    full_data = json.loads(full_bundle.report_path.read_text(encoding="utf-8"))
    assert full_data["short_term_lufs_curve"] == full_bundle.report.short_term_lufs_curve

    runner = CliRunner()
    out_compact = tmp_path / "cli_compact.json"
    res_compact = runner.invoke(
        app,
        ["analyze", str(compact_bundle.mix_path), "--json", "-o", str(out_compact)],
    )
    assert res_compact.exit_code == 0, res_compact.output
    assert "short_term_lufs_curve" not in json.loads(res_compact.output)
    assert "short_term_lufs_curve" not in json.loads(out_compact.read_text(encoding="utf-8"))

    out_full = tmp_path / "cli_full.json"
    res_full = runner.invoke(
        app,
        [
            "analyze",
            str(compact_bundle.mix_path),
            "--json",
            "--include-curve",
            "-o",
            str(out_full),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    parsed_full = json.loads(res_full.output)
    assert "short_term_lufs_curve" in parsed_full
    assert len(parsed_full["short_term_lufs_curve"]) > 5
    assert json.loads(out_full.read_text(encoding="utf-8")) == parsed_full


def test_compare_reports_all_input_combinations_and_deltas(tmp_path) -> None:
    # Baseline: quiet 500 Hz mono tone with a click and DC offset
    base_buf = _sine(500.0, 2.0, amp=0.15)
    base_buf.data[:] += np.float32(0.05)
    base_buf.data[0, SAMPLE_RATE] += np.float32(0.85)

    # Candidate: louder 1500 Hz panned tone without clicks or DC offset
    cand_buf = _sine(1500.0, 2.0, amp=0.35, pan=0.4)

    base_wav = tmp_path / "base.wav"
    cand_wav = tmp_path / "cand.wav"
    base_buf.save_wav(base_wav)
    cand_buf.save_wav(cand_wav)

    base_rep = analyze_audio(base_wav)
    cand_rep = analyze_audio(cand_wav)

    base_compact_json = tmp_path / "base_compact.json"
    cand_compact_json = tmp_path / "cand_compact.json"
    base_full_json = tmp_path / "base_full.json"
    cand_full_json = tmp_path / "cand_full.json"
    base_compact_json.write_text(base_rep.to_json() + "\n", encoding="utf-8")
    cand_compact_json.write_text(cand_rep.to_json() + "\n", encoding="utf-8")
    base_full_json.write_text(base_rep.to_json(include_curve=True) + "\n", encoding="utf-8")
    cand_full_json.write_text(cand_rep.to_json(include_curve=True) + "\n", encoding="utf-8")

    diff_obj = compare_reports(base_rep, cand_rep)
    assert isinstance(diff_obj, ReportDiff)

    # All input combinations must produce identical results
    for b_in, c_in in [
        (base_wav, cand_wav),
        (base_compact_json, cand_compact_json),
        (base_full_json, cand_full_json),
        (base_compact_json, cand_full_json),
        (base_rep, cand_wav),
        (base_wav, cand_compact_json),
    ]:
        other = compare_reports(b_in, c_in)
        assert other.to_dict() == diff_obj.to_dict()

    # Signed deltas (candidate - baseline)
    assert diff_obj.integrated_lufs == pytest.approx(cand_rep.integrated_lufs - base_rep.integrated_lufs)
    assert diff_obj.integrated_lufs > 0.0
    assert diff_obj.short_term_lufs_max == pytest.approx(cand_rep.short_term_lufs_max - base_rep.short_term_lufs_max)
    assert diff_obj.short_term_lufs_min == pytest.approx(cand_rep.short_term_lufs_min - base_rep.short_term_lufs_min)
    assert diff_obj.momentary_lufs_max == pytest.approx(cand_rep.momentary_lufs_max - base_rep.momentary_lufs_max)
    assert diff_obj.lra_lu == pytest.approx(cand_rep.lra_lu - base_rep.lra_lu)

    assert diff_obj.sample_peak_dbfs == pytest.approx(cand_rep.sample_peak_dbfs - base_rep.sample_peak_dbfs)
    assert diff_obj.true_peak_dbtp == pytest.approx(cand_rep.true_peak_dbtp - base_rep.true_peak_dbtp)
    assert diff_obj.rms_dbfs == pytest.approx(cand_rep.rms_dbfs - base_rep.rms_dbfs)
    assert diff_obj.crest_factor_db == pytest.approx(cand_rep.crest_factor_db - base_rep.crest_factor_db)

    assert diff_obj.phase_correlation == pytest.approx(cand_rep.phase_correlation - base_rep.phase_correlation)
    assert diff_obj.side_to_mid_ratio_db == pytest.approx(cand_rep.side_to_mid_ratio_db - base_rep.side_to_mid_ratio_db)
    assert diff_obj.sub_bass_stereo_width == pytest.approx(cand_rep.sub_bass_stereo_width - base_rep.sub_bass_stereo_width)
    assert diff_obj.sub_bass_correlation == pytest.approx(cand_rep.sub_bass_correlation - base_rep.sub_bass_correlation)

    expected_bands = {"sub", "bass", "low_mid", "mid", "upper_mid", "air"}
    assert set(diff_obj.band_energy_db.keys()) == expected_bands
    assert set(diff_obj.band_energy_ratio.keys()) == expected_bands
    for band in expected_bands:
        assert diff_obj.band_energy_db[band] == pytest.approx(
            cand_rep.band_energy_db[band] - base_rep.band_energy_db[band]
        )
        assert diff_obj.band_energy_ratio[band] == pytest.approx(
            cand_rep.band_energy_ratio[band] - base_rep.band_energy_ratio[band]
        )
    assert diff_obj.spectral_centroid_hz == pytest.approx(cand_rep.spectral_centroid_hz - base_rep.spectral_centroid_hz)
    assert diff_obj.spectral_centroid_hz > 500.0
    assert diff_obj.spectral_tilt_db_per_oct == pytest.approx(
        cand_rep.spectral_tilt_db_per_oct - base_rep.spectral_tilt_db_per_oct
    )
    assert diff_obj.harshness_index_db == pytest.approx(cand_rep.harshness_index_db - base_rep.harshness_index_db)

    assert diff_obj.dc_offset_max == pytest.approx(cand_rep.dc_offset_max - base_rep.dc_offset_max)
    assert diff_obj.dc_offset_max < 0.0
    assert diff_obj.max_sample_jump == pytest.approx(cand_rep.max_sample_jump - base_rep.max_sample_jump)
    assert diff_obj.click_count == cand_rep.click_count - base_rep.click_count
    assert diff_obj.click_count < 0
    assert diff_obj.leading_silence_sec == pytest.approx(cand_rep.leading_silence_sec - base_rep.leading_silence_sec)
    assert diff_obj.trailing_silence_sec == pytest.approx(cand_rep.trailing_silence_sec - base_rep.trailing_silence_sec)
    assert diff_obj.has_nan_or_inf == {"baseline": False, "candidate": False}
    assert diff_obj.is_silent == {"baseline": False, "candidate": False}

    # Serialization and summary formatting
    parsed = json.loads(diff_obj.to_json())
    assert parsed == diff_obj.to_dict()
    summary = diff_obj.summary_text()
    assert "Report Diff" in summary
    assert "Loudness:" in summary
    assert "Bands:" in summary
    assert "Artifacts:" in summary

    # Boolean artifact transitions (silent -> non-silent, NaN -> clean)
    silent_rep = analyze_audio(AudioBuffer.silence(SAMPLE_RATE))
    nan_buf = _sine(440.0, 0.5, amp=0.2)
    nan_buf.data[0, 10] = np.nan
    nan_rep = analyze_audio(nan_buf)
    bool_diff = compare_reports(silent_rep, nan_rep)
    assert bool_diff.is_silent == {"baseline": True, "candidate": False}
    assert bool_diff.has_nan_or_inf == {"baseline": False, "candidate": True}

    with pytest.raises(FileNotFoundError):
        compare_reports(tmp_path / "missing.wav", cand_rep)
    with pytest.raises(TypeError):
        compare_reports(123, cand_rep)  # type: ignore[arg-type]


def test_cli_compare_command(tmp_path) -> None:
    from typer.testing import CliRunner

    from vibewhl.cli import app

    v1 = tmp_path / "v1.wav"
    v2 = tmp_path / "v2.wav"
    _sine(440.0, 1.0, amp=0.2).save_wav(v1)
    _sine(880.0, 1.0, amp=0.4).save_wav(v2)

    runner = CliRunner()
    res_text = runner.invoke(app, ["compare", str(v1), str(v2)])
    assert res_text.exit_code == 0, res_text.output
    assert "Report Diff" in res_text.output
    assert "Loudness:" in res_text.output

    out_diff = tmp_path / "diff.json"
    res_json = runner.invoke(app, ["compare", str(v1), str(v2), "--json", "-o", str(out_diff)])
    assert res_json.exit_code == 0, res_json.output
    parsed = json.loads(res_json.output)
    assert parsed == compare_reports(v1, v2).to_dict()
    assert json.loads(out_diff.read_text(encoding="utf-8")) == parsed

    # Missing file returns exit code 1
    res_missing_base = runner.invoke(app, ["compare", str(tmp_path / "nope.wav"), str(v2)])
    assert res_missing_base.exit_code == 1
    res_missing_cand = runner.invoke(app, ["compare", str(v1), str(tmp_path / "nope.wav")])
    assert res_missing_cand.exit_code == 1

