"""Tests for curve profiles, ReportDiff, compare_reports, CLI options, and Session diff tracking."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import vibewhl
from vibewhl import SAMPLE_RATE, AudioBuffer, Session
from vibewhl.cli import app
from vibewhl.core import ReportDiff, analyze_audio, compare_reports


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


def test_top_level_exports() -> None:
    assert hasattr(vibewhl.core, "ReportDiff")
    assert hasattr(vibewhl.core, "compare_reports")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "ReportDiff")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "compare_reports")


def test_curve_modes_and_payload_sizes_for_three_minute_report() -> None:
    # Build a synthetic 180s report (1,771 100ms short-term LUFS points) from a real 4s analysis
    base_report = analyze_audio(_sine(440.0, 4.0, amp=0.25))
    t = np.linspace(0.0, 177.0, 1771)
    long_curve = [round(float(-16.0 + 4.0 * np.sin(x / 20.0)), 2) for x in t]
    report_180s = replace(
        base_report,
        num_samples=180 * SAMPLE_RATE,
        duration_seconds=180.0,
        short_term_lufs_curve=long_curve,
    )

    # Default ("full") preserves exact schema and all 1,771 points
    full_dict = report_180s.to_dict()
    full_json = report_180s.to_json()
    assert full_dict == report_180s.to_dict(curve_mode="full")
    assert full_json == report_180s.to_json(curve_mode="full")
    assert len(full_dict["short_term_lufs_curve"]) == 1771
    assert "short_term_lufs_curve_hop_sec" not in full_dict

    # "downsampled" caps to 60 points, records hop_sec, and stays under 2,500 bytes
    ds_dict = report_180s.to_dict(curve_mode="downsampled", curve_max_points=60)
    ds_json = report_180s.to_json(curve_mode="downsampled", curve_max_points=60)
    assert len(ds_dict["short_term_lufs_curve"]) == 60
    assert ds_dict["short_term_lufs_curve_hop_sec"] == pytest.approx(
        0.1 * (1771 / 60), abs=1e-3
    )
    assert len(ds_json.encode("utf-8")) < 2500

    # Custom curve_max_points works (including 1)
    ds_10 = report_180s.to_dict(curve_mode="downsampled", curve_max_points=10)
    assert len(ds_10["short_term_lufs_curve"]) == 10
    ds_1 = report_180s.to_dict(curve_mode="downsampled", curve_max_points=1)
    assert len(ds_1["short_term_lufs_curve"]) == 1
    assert ds_1["short_term_lufs_curve"][0] == pytest.approx(
        float(np.mean(long_curve)), abs=0.02
    )

    # "none" omits short_term_lufs_curve and stays under 1,700 bytes
    none_dict = report_180s.to_dict(curve_mode="none")
    none_json = report_180s.to_json(curve_mode="none")
    assert "short_term_lufs_curve" not in none_dict
    assert "short_term_lufs_curve_hop_sec" not in none_dict
    assert len(none_json.encode("utf-8")) < 1700


def test_downsampled_short_and_empty_curves() -> None:
    # Short clip has fewer than 60 curve points -> preserved at 0.1s hop
    short_report = analyze_audio(_sine(440.0, 4.0, amp=0.25))
    assert len(short_report.short_term_lufs_curve) < 60
    ds_short = short_report.to_dict(curve_mode="downsampled", curve_max_points=60)
    assert ds_short["short_term_lufs_curve"] == short_report.short_term_lufs_curve
    assert ds_short["short_term_lufs_curve_hop_sec"] == pytest.approx(0.1)

    # Empty buffer has 0 curve points
    empty_report = analyze_audio(AudioBuffer(np.zeros((2, 0), dtype=np.float32)))
    ds_empty = empty_report.to_dict(curve_mode="downsampled", curve_max_points=60)
    assert ds_empty["short_term_lufs_curve"] == []
    assert ds_empty["short_term_lufs_curve_hop_sec"] == pytest.approx(0.1)


def test_curve_mode_and_max_points_validation() -> None:
    report = analyze_audio(_sine(440.0, 1.0, amp=0.2))

    with pytest.raises(ValueError, match="Unknown curve_mode"):
        report.to_dict(curve_mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown curve_mode"):
        report.to_json(curve_mode="compact")  # type: ignore[arg-type]

    for bad_max in (0, -5, True, False):
        with pytest.raises(ValueError, match="curve_max_points"):
            report.to_dict(curve_mode="downsampled", curve_max_points=bad_max)  # type: ignore[arg-type]


def test_compare_reports_and_report_diff_methods() -> None:
    base_buf = _sine(440.0, 2.0, amp=0.15)
    cand_arr = _sine(1000.0, 2.0, amp=0.30).data.copy()
    cand_arr[0, SAMPLE_RATE // 2] += 0.85  # inject a click
    cand_buf = AudioBuffer(cand_arr)

    base_rep = analyze_audio(base_buf)
    cand_rep = analyze_audio(cand_buf)

    diff = compare_reports(base_rep, cand_rep)
    assert isinstance(diff, ReportDiff)

    # Candidate is ~6 dB louder, higher centroid, and has more clicks
    assert diff.integrated_lufs_delta > 4.0
    assert diff.rms_dbfs_delta > 4.0
    assert diff.sample_peak_dbfs_delta > 4.0
    assert diff.spectral_centroid_hz_delta > 400.0
    assert set(diff.band_energy_db_delta.keys()) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }
    assert set(diff.band_energy_ratio_delta.keys()) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }
    assert diff.band_energy_db_delta["mid"] > 10.0
    assert diff.baseline_click_count == 0
    assert diff.candidate_click_count >= 1
    assert (
        diff.click_count_delta == diff.candidate_click_count - diff.baseline_click_count
    )
    assert diff.has_nan_or_inf_baseline is False
    assert diff.has_nan_or_inf_candidate is False
    assert diff.is_silent_baseline is False
    assert diff.is_silent_candidate is False

    # Accepts dicts from any curve_mode (including "none")
    diff_from_none_dict = compare_reports(base_rep.to_dict(curve_mode="none"), cand_rep)
    assert diff_from_none_dict.to_dict() == diff.to_dict()

    # JSON serialization & summary_text
    parsed = json.loads(diff.to_json())
    assert parsed["integrated_lufs_delta"] == pytest.approx(diff.integrated_lufs_delta)
    summary = diff.summary_text()
    assert "Audio Analysis Diff" in summary
    assert "Loudness:" in summary
    assert "Bands:" in summary
    assert "Artifacts:" in summary

    # Frozen dataclass
    with pytest.raises(AttributeError):
        diff.integrated_lufs_delta = 0.0  # type: ignore[misc]


def test_cli_analyze_curve_modes_and_compare(tmp_path: Path) -> None:
    runner = CliRunner()
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    _sine(440.0, 4.0, amp=0.15).save_wav(wav_a)
    _sine(440.0, 4.0, amp=0.30).save_wav(wav_b)

    # --curve-mode none applies to stdout and -o
    out_none = tmp_path / "report_none.json"
    res_none = runner.invoke(
        app,
        ["analyze", str(wav_a), "--json", "--curve-mode", "none", "-o", str(out_none)],
    )
    assert res_none.exit_code == 0, res_none.output
    data_none = json.loads(res_none.output)
    assert data_none["ok"] is True
    assert "short_term_lufs_curve" not in data_none
    assert json.loads(out_none.read_text(encoding="utf-8")) == {
        k: v for k, v in data_none.items() if k != "ok"
    }

    # --curve-mode downsampled applies to stdout and -o
    out_ds = tmp_path / "report_ds.json"
    res_ds = runner.invoke(
        app,
        [
            "analyze",
            str(wav_a),
            "--json",
            "--curve-mode",
            "downsampled",
            "-o",
            str(out_ds),
        ],
    )
    assert res_ds.exit_code == 0, res_ds.output
    data_ds = json.loads(res_ds.output)
    assert data_ds["ok"] is True
    assert "short_term_lufs_curve" in data_ds
    assert "short_term_lufs_curve_hop_sec" in data_ds
    assert len(data_ds["short_term_lufs_curve"]) <= 60
    assert json.loads(out_ds.read_text(encoding="utf-8")) == {
        k: v for k, v in data_ds.items() if k != "ok"
    }

    # Invalid --curve-mode exits non-zero
    res_bad = runner.invoke(app, ["analyze", str(wav_a), "--curve-mode", "bogus"])
    assert res_bad.exit_code != 0

    # --compare against baseline WAV (text & JSON)
    res_cmp_text = runner.invoke(app, ["analyze", str(wav_b), "--compare", str(wav_a)])
    assert res_cmp_text.exit_code == 0, res_cmp_text.output
    assert "Audio Analysis Diff" in res_cmp_text.output

    out_diff = tmp_path / "diff.json"
    res_cmp_json = runner.invoke(
        app,
        ["analyze", str(wav_b), "--compare", str(wav_a), "--json", "-o", str(out_diff)],
    )
    assert res_cmp_json.exit_code == 0, res_cmp_json.output
    diff_data = json.loads(res_cmp_json.output)
    assert diff_data["ok"] is True
    assert diff_data["integrated_lufs_delta"] == pytest.approx(6.02, abs=0.3)
    assert json.loads(out_diff.read_text(encoding="utf-8")) == {
        k: v for k, v in diff_data.items() if k != "ok"
    }

    # --compare against baseline JSON (including curve_mode="none" report)
    res_cmp_from_json = runner.invoke(
        app,
        ["analyze", str(wav_b), "--compare", str(out_none), "--json"],
    )
    assert res_cmp_from_json.exit_code == 0, res_cmp_from_json.output
    assert json.loads(res_cmp_from_json.output)[
        "integrated_lufs_delta"
    ] == pytest.approx(diff_data["integrated_lufs_delta"], abs=1e-6)

    # Missing baseline exits 3 (EXIT_NOT_FOUND)
    res_missing = runner.invoke(
        app, ["analyze", str(wav_b), "--compare", str(tmp_path / "missing.json")]
    )
    assert res_missing.exit_code == 3

    # Corrupt baseline JSON exits 1
    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    res_corrupt = runner.invoke(
        app, ["analyze", str(wav_b), "--compare", str(corrupt_json)]
    )
    assert res_corrupt.exit_code == 1


def test_session_render_curve_mode_and_automatic_diff(tmp_path: Path) -> None:
    out_dir = tmp_path / "session_out"

    # Invalid report_curve_mode raises ValueError before creating out_dir
    sess_bad = Session(bpm=120.0, bars=1, title="bad_mode")
    sess_bad.add_track("tone", audio=_sine(440.0, 2.0, amp=0.25))
    with pytest.raises(ValueError, match="Unknown curve_mode"):
        sess_bad.render(out_dir, write_report=True, report_curve_mode="bad")  # type: ignore[arg-type]
    assert not out_dir.exists()

    # Render 1 with report_curve_mode="none" -> no report_diff.json yet
    sess1 = Session(bpm=120.0, bars=2, title="iter1")
    dur = sess1.timeline.bars_to_seconds(2)
    sess1.add_track("tone", audio=_sine(440.0, dur, amp=0.25))
    b1 = sess1.render(
        out_dir, target_lufs=-16.0, write_report=True, report_curve_mode="none"
    )

    assert b1.report is not None
    assert b1.report_path == out_dir / "report.json"
    assert b1.report_diff is None
    assert b1.report_diff_path is None
    assert not (out_dir / "report_diff.json").exists()
    r1_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "short_term_lufs_curve" not in r1_json

    # Render 2 to same out_dir with higher target_lufs and report_curve_mode="downsampled"
    sess2 = Session(bpm=120.0, bars=2, title="iter2")
    sess2.add_track("tone", audio=_sine(440.0, dur, amp=0.25))
    b2 = sess2.render(
        out_dir, target_lufs=-12.0, write_report=True, report_curve_mode="downsampled"
    )

    assert b2.report is not None
    assert b2.report_diff is not None
    assert b2.report_diff_path == out_dir / "report_diff.json"
    assert b2.report_diff_path.exists()
    assert b2.report_diff.integrated_lufs_delta == pytest.approx(4.0, abs=0.6)

    r2_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "short_term_lufs_curve_hop_sec" in r2_json
    assert len(r2_json["short_term_lufs_curve"]) <= 60

    diff_json = json.loads((out_dir / "report_diff.json").read_text(encoding="utf-8"))
    assert diff_json["integrated_lufs_delta"] == pytest.approx(
        b2.report_diff.integrated_lufs_delta
    )


def test_session_render_skips_diff_on_corrupt_report_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "corrupt_out"
    out_dir.mkdir(parents=True)
    (out_dir / "report.json").write_text("{broken json!!!", encoding="utf-8")

    sess = Session(bpm=120.0, bars=1, title="corrupt_recovery")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))
    bundle = sess.render(out_dir, target_lufs=-14.0, write_report=True)

    assert bundle.report is not None
    assert bundle.report_path == out_dir / "report.json"
    assert bundle.report_diff is None
    assert bundle.report_diff_path is None
    assert not (out_dir / "report_diff.json").exists()
    # Fresh report.json was written cleanly
    parsed = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert parsed["sample_rate"] == SAMPLE_RATE


def test_session_render_rollback_leaves_no_stale_report_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "rollback_out"
    sess = Session(bpm=120.0, bars=1, title="rollback_test")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))

    # First render succeeds -> creates report.json (no report_diff.json)
    b1 = sess.render(out_dir, target_lufs=-16.0, write_report=True)
    assert b1.report_path is not None
    original_report_text = b1.report_path.read_text(encoding="utf-8")
    assert not (out_dir / "report_diff.json").exists()

    # Second render fails right when replacing report_diff.json -> full rollback
    real_replace = os.replace

    def failing_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        if (
            Path(dst).name == "report_diff.json"
            and Path(src).name == "report_diff.json"
        ):
            raise OSError("Simulated atomic swap failure for report_diff.json")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="Simulated atomic swap failure"):
        sess.render(out_dir, target_lufs=-12.0, write_report=True)

    # Original report.json is restored and no stale report_diff.json exists
    assert (out_dir / "report.json").read_text(encoding="utf-8") == original_report_text
    assert not (out_dir / "report_diff.json").exists()
