"""CLI tests for init, render, preview, sounds --preview, and expanded doctor checks."""

from __future__ import annotations

import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.cli import app
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.playback import PlaybackResult, detect_playback_backends, play_audio
from vibewhl.instruments.sample_library import list_samples

runner = CliRunner()


# ------------------------------------------------------------------ init & render


@pytest.mark.parametrize("template", ["house", "ambient", "sfx"])
def test_cli_init_and_render_templates_offline(tmp_path: Path, template: str) -> None:
    proj_dir = tmp_path / f"proj_{template}"
    res_init = runner.invoke(app, ["init", str(proj_dir), "--template", template])
    assert res_init.exit_code == 0, res_init.output
    script = proj_dir / "song.py"
    assert script.is_file()

    # Overwrite protection without --force
    original_text = script.read_text(encoding="utf-8")
    script.write_text("# custom edit\n" + original_text, encoding="utf-8")
    res_no_force = runner.invoke(app, ["init", str(proj_dir), "--template", template])
    assert res_no_force.exit_code != 0
    assert "--force" in res_no_force.output
    assert script.read_text(encoding="utf-8").startswith("# custom edit\n")

    # Overwrite succeeds with --force
    res_force = runner.invoke(app, ["init", str(proj_dir), "--template", template, "--force"])
    assert res_force.exit_code == 0, res_force.output
    assert not script.read_text(encoding="utf-8").startswith("# custom edit\n")

    # Render offline to custom output directory
    out_dir = tmp_path / f"render_{template}"
    res_render = runner.invoke(app, ["render", str(script), "--out", str(out_dir)])
    assert res_render.exit_code == 0, res_render.output
    mix_wav = out_dir / "mix.wav"
    assert mix_wav.is_file()
    assert str(mix_wav) in res_render.output

    buf = AudioBuffer.load_wav(mix_wav)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.shape[0] == 2
    assert buf.num_samples > SAMPLE_RATE
    assert buf.peak_dbfs() > -35.0
    assert np.all(np.isfinite(buf.data))


def test_cli_init_invalid_template(tmp_path: Path) -> None:
    res = runner.invoke(app, ["init", str(tmp_path / "bad"), "--template", "nonexistent"])
    assert res.exit_code != 0
    assert "Unknown template" in res.output


def test_cli_render_out_file_and_error_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing script
    res_missing = runner.invoke(app, ["render", str(tmp_path / "does_not_exist.py")])
    assert res_missing.exit_code != 0
    assert "Script not found" in res_missing.output

    # Failing script
    bad_script = tmp_path / "broken.py"
    bad_script.write_text("raise RuntimeError('boom in song')\n", encoding="utf-8")
    res_bad = runner.invoke(app, ["render", str(bad_script)])
    assert res_bad.exit_code != 0
    assert "RuntimeError" in res_bad.output
    assert "boom in song" in res_bad.output

    # Minimal valid script rendering to an explicit .wav file path
    mini_script = tmp_path / "mini.py"
    mini_script.write_text(
        "from pathlib import Path\n"
        "from vibewhl import Session, SFX\n"
        "s = Session(bpm=120.0, bars=1.0, title='mini')\n"
        "s.add_track('fx', SFX.render('impact', duration_seconds=1.0))\n"
        "s.render(Path(__file__).parent / 'default_out', target_lufs=-14.0)\n",
        encoding="utf-8",
    )
    custom_wav = tmp_path / "custom_mix.wav"
    res_wav = runner.invoke(app, ["render", str(mini_script), "--out", str(custom_wav)])
    assert res_wav.exit_code == 0, res_wav.output
    assert custom_wav.is_file()
    buf = AudioBuffer.load_wav(custom_wav)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.peak_dbfs() > -40.0

    # Missing ffmpeg when --format m4a is requested
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    res_m4a = runner.invoke(app, ["render", str(mini_script), "--format", "m4a"])
    assert res_m4a.exit_code != 0
    assert "ffmpeg" in res_m4a.output.lower()
    assert "--format wav" in res_m4a.output


# ------------------------------------------------------------------ preview & sounds --preview


def test_cli_preview_all_sound_kinds_to_wav(tmp_path: Path) -> None:
    audio_sample = list_samples(kind="audio")[0].id
    ds_patch = list_samples(kind="drumsynth")[0].id

    cases = [
        ("supersaw", "synth", ["--duration", "0.5", "--note", "C4,E4,G4"]),
        ("b-kick-punchy", "drum", []),
        (audio_sample, "sample", []),
        (ds_patch, "drumsynth", []),
    ]

    for idx, (sound_id, expected_kind, extra_args) in enumerate(cases):
        out_wav = tmp_path / f"preview_{idx}.wav"
        res = runner.invoke(app, ["preview", sound_id, "--out", str(out_wav), *extra_args])
        assert res.exit_code == 0, f"{sound_id}: {res.output}"
        assert f"[{expected_kind}]" in res.output
        assert out_wav.is_file()
        buf = AudioBuffer.load_wav(out_wav)
        assert buf.sample_rate == SAMPLE_RATE
        assert buf.shape[0] == 2
        assert buf.num_samples > 0
        assert buf.peak_dbfs() > -60.0


def test_cli_preview_unknown_sound(tmp_path: Path) -> None:
    res = runner.invoke(app, ["preview", "definitely_not_a_real_sound_xyz_123", "--out", str(tmp_path / "x.wav")])
    assert res.exit_code != 0
    assert "Unknown sound" in res.output


def test_cli_preview_play_invokes_first_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    invoked: list[tuple[list[str], Path]] = []

    monkeypatch.setattr("vibewhl.core.playback.detect_playback_backends", lambda: ["ffplay", "aplay"])

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            self.returncode = 0
            invoked.append((cmd, Path(cmd[-1])))

        def communicate(self) -> tuple[bytes, bytes]:
            return b"", b""

    monkeypatch.setattr(subprocess, "Popen", _FakeProc)

    res = runner.invoke(app, ["preview", "b-kick-punchy", "--play"])
    assert res.exit_code == 0, res.output
    assert "played via ffplay" in res.output
    assert len(invoked) == 1
    assert invoked[0][0][0] == "ffplay"


def test_cli_preview_play_keyboard_interrupt_exits_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    terminated = False

    monkeypatch.setattr("vibewhl.core.playback.detect_playback_backends", lambda: ["ffplay"])

    class _InterruptProc:
        def __init__(self, _cmd: list[str], **_kwargs: Any) -> None:
            self.returncode = 0

        def communicate(self) -> tuple[bytes, bytes]:
            raise KeyboardInterrupt

        def terminate(self) -> None:
            nonlocal terminated
            terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(subprocess, "Popen", _InterruptProc)

    res = runner.invoke(app, ["preview", "b-kick-punchy", "--play"])
    assert res.exit_code == 0, res.output
    assert terminated is True
    assert "interrupted" in res.output.lower()


def test_cli_preview_play_headless_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vibewhl.core.playback.detect_playback_backends", list)

    out_wav = tmp_path / "fallback.wav"
    res = runner.invoke(app, ["preview", "b-kick-punchy", "--play", "--out", str(out_wav)])
    assert res.exit_code == 0, res.output
    assert "Playback unavailable" in res.output
    assert str(out_wav) in res.output
    assert out_wav.is_file()


def test_cli_sounds_with_preview_option(tmp_path: Path) -> None:
    out_wav = tmp_path / "kick_preview.wav"
    res = runner.invoke(
        app,
        ["sounds", "--query", "kick", "--limit", "5", "--preview", "b-kick-punchy", "--out", str(out_wav)],
    )
    assert res.exit_code == 0, res.output
    assert "Sample matches" in res.output
    assert "Preview [drum] 'b-kick-punchy'" in res.output
    assert out_wav.is_file()


def test_playback_detect_and_play_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == "ffplay" else None)
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    assert detect_playback_backends() == ["ffplay"]

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert detect_playback_backends() == []
    buf = AudioBuffer.silence(480)
    assert play_audio(buf) == PlaybackResult(played=False, backend=None)


# ------------------------------------------------------------------ doctor


def test_cli_doctor_healthy_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sb_dir = tmp_path / "soundbanks"
    sb_dir.mkdir()
    monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(sb_dir))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "ffplay") else None)
    monkeypatch.setattr("vibewhl.cli.detect_playback_backends", lambda: ["ffplay", "aplay"])

    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "FFmpeg:       OK (/usr/bin/ffmpeg" in res.output
    assert "SoundbankDir: OK (writable)" in res.output
    assert "Playback:     OK (ffplay, aplay)" in res.output


def test_cli_doctor_degraded_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ro_dir = tmp_path / "readonly_soundbanks"
    ro_dir.mkdir()
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(ro_dir))
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        monkeypatch.setattr("vibewhl.cli.detect_playback_backends", list)

        res = runner.invoke(app, ["doctor"])
        assert res.exit_code == 0, res.output
        assert "FFmpeg:       WARNING" in res.output
        assert "SoundbankDir: WARNING (not writable" in res.output
        assert "Playback:     WARNING" in res.output
    finally:
        ro_dir.chmod(stat.S_IRWXU)
