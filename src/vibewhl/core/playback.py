"""Local audio playback with multi-backend fallback and headless safety.

Inspired by ``pydub.playback.play()``: detects available CLI players
(``ffplay``, OS-native ``afplay``/``paplay``/``aplay``/``winsound``) and
optional ``sounddevice`` without adding mandatory runtime dependencies.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vibewhl.core._m4a import _safe_ffmpeg_file_arg, _safe_player_file_arg
from vibewhl.core.buffer import AudioBuffer


@dataclass(frozen=True)
class PlaybackResult:
    """Outcome of a local audio playback attempt."""

    played: bool
    backend: str | None = None
    interrupted: bool = False
    error: str | None = None


def detect_playback_backends() -> list[str]:
    """Return available local audio playback backends in priority order."""
    backends: list[str] = []

    if shutil.which("ffplay"):
        backends.append("ffplay")

    if sys.platform == "darwin":
        if shutil.which("afplay"):
            backends.append("afplay")
    elif sys.platform.startswith("linux"):
        if shutil.which("paplay"):
            backends.append("paplay")
        if shutil.which("aplay"):
            backends.append("aplay")
    elif sys.platform == "win32":
        if importlib.util.find_spec("winsound") is not None:
            backends.append("winsound")

    if importlib.util.find_spec("sounddevice") is not None:
        backends.append("sounddevice")

    return backends


def _build_player_command(backend: str, wav_path: Path) -> list[str]:
    if backend == "ffplay":
        return [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            _safe_ffmpeg_file_arg(wav_path),
        ]
    if backend == "afplay":
        return ["afplay", _safe_player_file_arg(wav_path)]
    if backend == "paplay":
        return ["paplay", "--", _safe_player_file_arg(wav_path)]
    if backend == "aplay":
        return ["aplay", "-q", "--", _safe_player_file_arg(wav_path)]
    raise ValueError(f"Unsupported subprocess playback backend: {backend}")


def _play_subprocess(backend: str, wav_path: Path) -> PlaybackResult:
    cmd = _build_player_command(backend, wav_path)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _, stderr_bytes = proc.communicate()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)
        return PlaybackResult(played=True, backend=backend, interrupted=True)

    if proc.returncode != 0:
        err = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
        return PlaybackResult(
            played=False,
            backend=backend,
            error=err or f"{backend} exited with code {proc.returncode}",
        )
    return PlaybackResult(played=True, backend=backend)


def _play_sounddevice(buf: AudioBuffer) -> PlaybackResult:
    import sounddevice as sd  # type: ignore[import-not-found]

    try:
        sd.play(buf.to_frames_channels(), samplerate=buf.sample_rate)
        sd.wait()
        return PlaybackResult(played=True, backend="sounddevice")
    except KeyboardInterrupt:
        sd.stop()
        return PlaybackResult(played=True, backend="sounddevice", interrupted=True)
    except Exception as exc:  # noqa: BLE001
        return PlaybackResult(played=False, backend="sounddevice", error=str(exc))


def _play_winsound(wav_path: Path) -> PlaybackResult:
    if sys.platform != "win32":
        return PlaybackResult(
            played=False,
            backend="winsound",
            error="winsound is only available on Windows",
        )
    import winsound

    try:
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        return PlaybackResult(played=True, backend="winsound")
    except KeyboardInterrupt:
        winsound.PlaySound(None, winsound.SND_PURGE)
        return PlaybackResult(played=True, backend="winsound", interrupted=True)
    except Exception as exc:  # noqa: BLE001
        return PlaybackResult(played=False, backend="winsound", error=str(exc))


def play_audio(
    buf: AudioBuffer,
    *,
    wav_path: Path | None = None,
    backend: str | None = None,
) -> PlaybackResult:
    """Play an AudioBuffer by trying available local playback backends in priority order.

    If ``wav_path`` is not supplied and a file-based player is tried, a single
    temporary WAV file is created lazily and removed after playback completes.
    Returns ``PlaybackResult(played=False, backend=None)`` when no backend is
    installed, or the last failure ``PlaybackResult`` if all available backends fail.
    """
    available = [backend] if backend is not None else detect_playback_backends()
    if not available:
        return PlaybackResult(played=False, backend=None)

    temp_file: Path | None = None
    target_path = wav_path
    last_result: PlaybackResult = PlaybackResult(played=False, backend=None)
    try:
        for chosen in available:
            if chosen == "sounddevice":
                result = _play_sounddevice(buf)
            else:
                if target_path is None:
                    with tempfile.NamedTemporaryFile(
                        prefix="vibewhl-play-",
                        suffix=".wav",
                        delete=False,
                    ) as fh:
                        temp_file = Path(fh.name)
                    buf.save_wav(temp_file, subtype="PCM_16")
                    target_path = temp_file

                if chosen == "winsound":
                    result = _play_winsound(target_path)
                else:
                    result = _play_subprocess(chosen, target_path)

            if result.played or result.interrupted:
                return result
            last_result = result
        return last_result
    finally:
        if temp_file is not None and temp_file.exists():
            temp_file.unlink(missing_ok=True)
