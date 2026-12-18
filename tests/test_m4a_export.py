"""Tests for AudioBuffer.save_m4a and Session.render(..., export_m4a=True)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, Session


def _sine_buffer(seconds: float = 0.5, freq_hz: float = 440.0) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    return AudioBuffer(np.vstack([wave, wave]).astype(np.float32))


def test_save_m4a_missing_ffmpeg_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    buf = _sine_buffer(0.1)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        buf.save_m4a(tmp_path / "out.m4a")


def test_save_m4a_invalid_args_raise(tmp_path: Path) -> None:
    buf = _sine_buffer(0.1)
    with pytest.raises(ValueError, match="bitrate"):
        buf.save_m4a(tmp_path / "out.m4a", bitrate="-invalid")
    with pytest.raises(ValueError, match="codec"):
        buf.save_m4a(tmp_path / "out.m4a", codec="-aac")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_save_m4a_writes_valid_aac(tmp_path: Path) -> None:
    out = tmp_path / "tone.m4a"
    buf = _sine_buffer(0.5)
    written = buf.save_m4a(out, bitrate="192k")
    assert written == out
    assert out.exists() and out.stat().st_size > 0

    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "json",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(res.stdout)
        stream = info["streams"][0]
        assert stream["codec_name"] == "aac"
        assert int(stream["sample_rate"]) == SAMPLE_RATE
        assert int(stream["channels"]) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_session_render_export_m4a(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0, title="m4a_test")
    s.add_track("tone", _sine_buffer(2.0))
    bundle = s.render(tmp_path / "out", target_lufs=-14.0, export_m4a=True, m4a_bitrate="192k")
    assert bundle.mix_path.exists()
    assert bundle.mix_m4a_path is not None
    assert bundle.mix_m4a_path.exists()
    assert bundle.mix_m4a_path.name == "mix.m4a"
    assert bundle.mix_m4a_path.stat().st_size > 0
