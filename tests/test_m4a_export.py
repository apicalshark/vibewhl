"""Tests for AudioBuffer.save_m4a and Session.render(..., export_m4a=True)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, Session
from vibewhl.assembly import session as session_mod


def _sine_buffer(
    seconds: float = 0.5, freq_hz: float = 440.0, amp: float = 0.25
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = amp * np.sin(2.0 * np.pi * freq_hz * t)
    return AudioBuffer(np.vstack([wave, wave]).astype(np.float32))


def test_save_m4a_missing_ffmpeg_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    buf = _sine_buffer(0.1)
    with pytest.raises(RuntimeError, match="ffmpeg") as exc_info:
        buf.save_m4a(tmp_path / "out.m4a")
    msg = str(exc_info.value).lower()
    assert "apt install" not in msg
    assert "brew install" not in msg


def test_save_m4a_invalid_args_raise(tmp_path: Path) -> None:
    buf = _sine_buffer(0.1)
    with pytest.raises(ValueError, match="bitrate"):
        buf.save_m4a(tmp_path / "out.m4a", bitrate="-invalid")
    with pytest.raises(ValueError, match="codec"):
        buf.save_m4a(tmp_path / "out.m4a", codec="-aac")
    with pytest.raises(ValueError, match="max_peak_dbfs"):
        buf.save_m4a(tmp_path / "out.m4a", max_peak_dbfs=float("nan"))


def test_session_render_m4a_preflight_missing_ffmpeg_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("master_bus must not run when ffmpeg preflight fails")

    monkeypatch.setattr(session_mod, "master_bus", _fail_if_called)

    s = Session(bpm=120.0, bars=2.0, title="preflight_missing_ffmpeg")
    s.add_track("tone", _sine_buffer(2.0))
    out_dir = tmp_path / "out"

    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match=r"ffmpeg.*export_m4a=False") as exc_info:
        s.render(out_dir, export_m4a=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert "install" in str(exc_info.value).lower()
    assert not out_dir.exists()
    assert elapsed_ms < 10.0, f"Preflight took {elapsed_ms:.2f} ms (expected < 10 ms)"


def test_session_render_m4a_preflight_invalid_options_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("master_bus must not run when M4A option preflight fails")

    monkeypatch.setattr(session_mod, "master_bus", _fail_if_called)

    s = Session(bpm=120.0, bars=1.0, title="preflight_invalid_opts")
    s.add_track("tone", _sine_buffer(1.0))
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="bitrate"):
        s.render(out_dir, export_m4a=True, m4a_bitrate="-bad")
    with pytest.raises(ValueError, match="codec"):
        s.render(out_dir, export_m4a=True, m4a_codec="-aac")
    with pytest.raises(ValueError, match="max_peak_dbfs"):
        s.render(out_dir, export_m4a=True, m4a_max_peak_dbfs=float("inf"))
    assert not out_dir.exists()


def test_session_render_m4a_encode_failure_leaves_existing_outputs_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    s = Session(bpm=120.0, bars=1.0, title="stage_before_publish")
    s.add_track("tone", _sine_buffer(2.0))
    first = s.render(out_dir, target_lufs=-14.0, write_report=True, export_m4a=False)

    orig_mix_bytes = first.mix_path.read_bytes()
    orig_mix_inode = first.mix_path.stat().st_ino
    orig_report_text = first.report_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
    orig_stem_path = first.stems_dir / "tone.wav"
    orig_stem_inode = orig_stem_path.stat().st_ino

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def _failing_run(*_args, **_kwargs) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=["ffmpeg"],
            returncode=1,
            stdout=b"",
            stderr=b"simulated ffmpeg failure",
        )

    monkeypatch.setattr(subprocess, "run", _failing_run)

    replace_calls: list[tuple[object, object]] = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)

    with pytest.raises(RuntimeError, match="simulated ffmpeg failure"):
        s.render(out_dir, target_lufs=-14.0, write_report=True, export_m4a=True)

    # Encoding failed during staging, so os.replace was never called (no rollback cycle)
    assert replace_calls == []
    assert first.mix_path.read_bytes() == orig_mix_bytes
    assert first.mix_path.stat().st_ino == orig_mix_inode
    assert first.report_path is not None
    assert first.report_path.read_text(encoding="utf-8") == orig_report_text
    assert orig_stem_path.stat().st_ino == orig_stem_inode
    assert not (out_dir / "mix.m4a").exists()


def test_save_m4a_default_no_trim_and_explicit_trim_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    captured_pcm: list[bytes] = []

    def _mock_run(cmd, *, input=b"", **_kwargs) -> subprocess.CompletedProcess[bytes]:
        captured_pcm.append(input)
        assert cmd[-1].startswith("file:")
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"mock-m4a")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", _mock_run)

    # Construct a buffer whose sample peak is -1.15 dBFS
    amp = float(10.0 ** (-1.15 / 20.0))
    buf = _sine_buffer(0.1, amp=amp)
    actual_peak_db = buf.peak_dbfs()
    assert actual_peak_db == pytest.approx(-1.15, abs=0.01)

    # Default save_m4a applies 0 dB attenuation and emits no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buf.save_m4a(tmp_path / "default.m4a")
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    pcm_default = np.frombuffer(captured_pcm[-1], dtype="<f4")
    assert float(20.0 * np.log10(np.max(np.abs(pcm_default)))) == pytest.approx(
        actual_peak_db, abs=1e-3
    )

    # Explicit max_peak_dbfs below buffer peak trims and emits UserWarning with exact dB reduction
    expected_trim_db = -2.8 - actual_peak_db
    with pytest.warns(UserWarning, match=rf"{expected_trim_db:.2f} dB"):
        buf.save_m4a(tmp_path / "trimmed.m4a", max_peak_dbfs=-2.8)
    pcm_trimmed = np.frombuffer(captured_pcm[-1], dtype="<f4")
    # 8x true-peak trim (#88) may place sample peak ~0.001 dB below max_peak_dbfs
    assert float(20.0 * np.log10(np.max(np.abs(pcm_trimmed)))) == pytest.approx(
        -2.8, abs=2e-3
    )

    # Explicit max_peak_dbfs above buffer peak does not trim or warn
    with warnings.catch_warnings(record=True) as caught_high:
        warnings.simplefilter("always")
        buf.save_m4a(tmp_path / "no_trim.m4a", max_peak_dbfs=-0.5)
    assert not [w for w in caught_high if issubclass(w.category, UserWarning)]


def test_session_render_m4a_default_preserves_loudness_and_explicit_trim_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    captured_pcm: list[bytes] = []

    def _mock_run(cmd, *, input=b"", **_kwargs) -> subprocess.CompletedProcess[bytes]:
        captured_pcm.append(input)
        assert cmd[-1].startswith("file:")
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"mock-m4a")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", _mock_run)

    s = Session(bpm=120.0, bars=1.0, title="m4a_trim_report")
    s.add_track("tone", _sine_buffer(2.0, amp=0.5))

    # 1. Default render: 0 dB extra M4A attenuation, no trim warning, report records 0.0
    out_default = tmp_path / "default"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle_default = s.render(
            out_default,
            target_lufs=-10.5,
            ceiling_dbtp=-1.0,
            write_report=True,
            export_m4a=True,
        )
    assert not [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "save_m4a" in str(w.message)
    ]
    assert bundle_default.mix_m4a_path == out_default / "mix.m4a"
    assert bundle_default.mix_m4a_path.exists()
    assert bundle_default.report is not None
    assert bundle_default.report.m4a_trim_db == 0.0
    report_data = json.loads(bundle_default.report_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert report_data["m4a_trim_db"] == 0.0
    pcm_default = np.frombuffer(captured_pcm[-1], dtype="<f4")
    assert float(20.0 * np.log10(np.max(np.abs(pcm_default)))) == pytest.approx(
        bundle_default.mix.peak_dbfs(), abs=1e-3
    )

    # 2. Explicit m4a_max_peak_dbfs below mastered peak: warns and records exact reduction
    out_trimmed = tmp_path / "trimmed"
    peak_before = bundle_default.mix.peak_dbfs()
    trim_ceil = peak_before - 2.0
    with pytest.warns(UserWarning, match=r"-2\.00 dB"):
        bundle_trimmed = s.render(
            out_trimmed,
            target_lufs=-10.5,
            ceiling_dbtp=-1.0,
            write_report=True,
            export_m4a=True,
            m4a_max_peak_dbfs=trim_ceil,
        )
    assert bundle_trimmed.report is not None
    # 8x true-peak trim may exceed sample-peak delta by ~0.001-0.002 dB
    assert bundle_trimmed.report.m4a_trim_db == pytest.approx(-2.0, abs=2e-3)
    report_trimmed = json.loads(bundle_trimmed.report_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert report_trimmed["m4a_trim_db"] == pytest.approx(-2.0, abs=2e-3)
    assert "M4A Export: Trim=-2.00 dB" in bundle_trimmed.report.summary_text()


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
    bundle = s.render(
        tmp_path / "out", target_lufs=-14.0, export_m4a=True, m4a_bitrate="192k"
    )
    assert bundle.mix_path.exists()
    assert bundle.mix_m4a_path is not None
    assert bundle.mix_m4a_path.exists()
    assert bundle.mix_m4a_path.name == "mix.m4a"
    assert bundle.mix_m4a_path.stat().st_size > 0


def test_media_subprocess_path_normalization_blocks_flag_and_protocol_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security (CWE-88): leading-hyphen and protocol-like paths never reach ffmpeg/players raw."""
    import io

    from vibewhl.core._m4a import _safe_ffmpeg_file_arg, _safe_player_file_arg
    from vibewhl.core.playback import _build_player_command
    from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    # NUL bytes are always rejected
    with pytest.raises(ValueError, match="Invalid local file path"):
        _safe_player_file_arg("bad\x00.wav")
    with pytest.raises(ValueError, match="Invalid local file path"):
        _safe_ffmpeg_file_arg("bad\x00.m4a")

    buf = AudioBuffer(np.zeros((2, 480), dtype=np.float32), sample_rate=SAMPLE_RATE)

    # 1. AudioBuffer.save_m4a with -version.m4a and pipe:1
    seen_run_cmds: list[list[str]] = []

    def _mock_run(cmd, **_kwargs) -> subprocess.CompletedProcess[bytes]:
        seen_run_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", _mock_run)
    for tricky in ("-version.m4a", "pipe:1"):
        buf.save_m4a(Path(tricky))
        cmd = seen_run_cmds[-1]
        assert tricky not in cmd
        assert cmd[-1] == f"file:{(tmp_path / tricky).resolve()}"

    # 2. AudioStreamWriter and AudioStreamReader with tricky filenames
    seen_popen_cmds: list[list[str]] = []

    class _DummyProc:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    def _mock_popen(cmd, **_kwargs) -> _DummyProc:
        seen_popen_cmds.append(list(cmd))
        return _DummyProc(list(cmd))

    monkeypatch.setattr(subprocess, "Popen", _mock_popen)

    for tricky in ("-version.m4a", "pipe:1"):
        with AudioStreamWriter(Path(tricky), format="m4a") as w:
            w.write(buf)
        cmd = seen_popen_cmds[-1]
        assert tricky not in cmd
        assert cmd[-1] == f"file:{(tmp_path / tricky).resolve()}"

    concat_file = tmp_path / "concat:demo.m4a"
    concat_file.write_bytes(b"not-a-valid-native-audio")
    with AudioStreamReader(Path("concat:demo.m4a"), allow_ffmpeg=True) as r:
        r.read_array(64)
    reader_cmd = seen_popen_cmds[-1]
    assert "concat:demo.m4a" not in reader_cmd
    idx_i = reader_cmd.index("-i")
    assert reader_cmd[idx_i + 1] == f"file:{concat_file.resolve()}"

    # 3. _build_player_command for ffplay, afplay, paplay, aplay
    tricky_wav = Path("-version.wav")
    expected_abs = str((tmp_path / tricky_wav).resolve())

    ffplay_cmd = _build_player_command("ffplay", tricky_wav)
    assert "-version.wav" not in ffplay_cmd
    assert ffplay_cmd[-1] == f"file:{expected_abs}"

    afplay_cmd = _build_player_command("afplay", tricky_wav)
    assert "-version.wav" not in afplay_cmd
    assert afplay_cmd[-1] == expected_abs

    for backend in ("paplay", "aplay"):
        cmd = _build_player_command(backend, tricky_wav)
        assert "-version.wav" not in cmd
        assert "--" in cmd
        assert cmd[cmd.index("--") + 1] == expected_abs
