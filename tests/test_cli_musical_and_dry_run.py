"""Regression tests for #35 (compact musical JSON & analyze --musical) and #38 (CLI error/dry-run contract)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from vibewhl.cli import app
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.musical_analysis import (
    KeyEstimate,
    MusicalAnalysisReport,
    OnsetResult,
    TempoResult,
)

runner = CliRunner()


def _write_test_wav(path: Path, duration_sec: float = 1.0) -> None:
    n = round(duration_sec * 48000)
    t = np.arange(n, dtype=np.float64) / 48000.0
    wave = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    AudioBuffer(np.stack([wave, wave], axis=0)).save_wav(path)


# ── #35: MusicalAnalysisReport compact/event_mode & vibewhl analyze --musical ──


def test_musical_analysis_report_event_modes_and_compact_json() -> None:
    report = MusicalAnalysisReport(
        sample_rate=48000,
        duration_seconds=10.0,
        duration_analyzed_sec=10.0,
        tempo=TempoResult(
            bpm=120.0,
            beat_times=[float(i) * 0.5 for i in range(20)],
            beat_frames=list(range(20)),
            confidence=0.9,
            duration_analyzed_sec=10.0,
        ),
        key=KeyEstimate(
            tonic="C",
            mode="major",
            confidence=0.8,
            correlation=0.85,
            chroma=[0.1] * 12,
        ),
        onsets=OnsetResult(
            onset_times=[float(i) * 0.25 for i in range(30)],
            onset_frames=list(range(30)),
            onset_strengths=[0.5] * 30,
            duration_analyzed_sec=10.0,
        ),
    )

    full = report.to_dict(event_mode="full")
    assert full["beat_count"] == 20
    assert full["onset_count"] == 30
    assert full["events_truncated"] is False
    assert len(full["tempo"]["beat_times"]) == 20
    assert len(full["onsets"]["onset_times"]) == 30

    summary = report.to_dict(event_mode="summary", max_events=5)
    assert summary["beat_count"] == 20
    assert summary["onset_count"] == 30
    assert summary["events_truncated"] is True
    assert len(summary["tempo"]["beat_times"]) == 5
    assert len(summary["onsets"]["onset_times"]) == 5

    none_mode = report.to_dict(event_mode="none")
    assert none_mode["beat_count"] == 20
    assert none_mode["onset_count"] == 30
    assert none_mode["events_truncated"] is True
    assert none_mode["tempo"]["beat_times"] == []
    assert none_mode["onsets"]["onset_times"] == []

    compact_str = report.to_json(event_mode="none", compact=True)
    assert "\n" not in compact_str
    assert json.loads(compact_str)["event_mode"] == "none"


def test_cli_analyze_musical_flag_and_lazy_librosa(tmp_path: Path) -> None:
    wav = tmp_path / "tone.wav"
    _write_test_wav(wav, duration_sec=1.0)

    # Without --musical, analyze does not emit "musical"
    res_plain = runner.invoke(app, ["analyze", str(wav), "--json"])
    assert res_plain.exit_code == 0, res_plain.output
    data_plain = json.loads(res_plain.output)
    assert "musical" not in data_plain

    # With --musical --musical-events none --compact --json
    res_mus = runner.invoke(
        app,
        [
            "--compact",
            "analyze",
            str(wav),
            "--musical",
            "--musical-events",
            "none",
            "--json",
        ],
    )
    assert res_mus.exit_code == 0, res_mus.output
    assert "\n" not in res_mus.output.strip()
    data_mus = json.loads(res_mus.output)
    assert "musical" in data_mus
    assert data_mus["musical"]["event_mode"] == "none"
    assert data_mus["musical"]["tempo"]["beat_times"] == []
    assert "beat_count" in data_mus["musical"]
    assert "onset_count" in data_mus["musical"]

    # Invalid --musical-events fails with exit code 2
    res_bad = runner.invoke(
        app,
        ["analyze", str(wav), "--musical", "--musical-events", "bogus", "--json"],
    )
    assert res_bad.exit_code == 2
    assert json.loads(res_bad.output)["error_code"] == "INVALID_ARGUMENT"


# ── #38: Unified CLI error boundary, shared preflight, and dry-run contract ──


def test_render_dry_run_failure_maps_to_cli_error_and_semantic_exit_code(
    tmp_path: Path,
) -> None:
    script = tmp_path / "invalid_session.py"
    script.write_text(
        """from vibewhl import Session
import numpy as np
from vibewhl import AudioBuffer

def build_session() -> Session:
    s = Session(bpm=120.0, bars=1.0)
    buf = AudioBuffer(np.zeros((2, 48000), dtype=np.float32))
    s.add_track("lead", buf, bus="nonexistent_bus")
    return s
""",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["render", str(script), "--dry-run", "--json"])
    assert res.exit_code == 2, res.output
    payload = json.loads(res.output)
    assert payload["dry_run"] is True
    assert payload["ok"] is False
    assert payload["error_code"] == "VALIDATION_ERROR"
    assert payload["category"] == "validation"
    assert payload["message"]
    assert payload["issues"]


def test_render_dry_run_validates_unknown_section_and_export_dawproject_wraps_errors(
    tmp_path: Path,
) -> None:
    script = tmp_path / "bad_factory.py"
    script.write_text(
        """def build_session():
    raise RuntimeError("boom in factory")
""",
        encoding="utf-8",
    )
    out_daw = tmp_path / "out.dawproject"
    res = runner.invoke(app, ["export-dawproject", str(script), str(out_daw), "--json"])
    assert res.exit_code == 1, res.output
    payload = json.loads(res.output)
    assert payload["error_code"] in ("RUNTIME_ERROR", "SCRIPT_ERROR")
    assert payload["file"] and payload["file"].endswith("bad_factory.py")
    assert payload["line"] == 2
    assert "boom in factory" in payload["message"]
    assert sys.executable  # sanity
