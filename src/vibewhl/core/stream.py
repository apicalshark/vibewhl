"""Constant-memory streaming audio I/O backed by Pedalboard and ffmpeg fallback."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pedalboard.io as pb_io
import soxr

from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer, validate_m4a_export
from vibewhl.core.export import ExportFormat

_FFMPEG_FALLBACK_EXTENSIONS: frozenset[str] = frozenset({".m4a", ".aac", ".mp4"})
_BYTES_PER_F32_STEREO_FRAME: int = CHANNELS * 4


def _is_m4a_or_aac_file(path: Path) -> bool:
    """Return True if ``path`` looks like an M4A/MP4/AAC container by extension or magic bytes."""
    if path.suffix.lower() in _FFMPEG_FALLBACK_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
    except OSError:
        return False
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return True
    return len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xF0) == 0xF0


def _normalize_channels(arr: np.ndarray) -> np.ndarray:
    """Normalize a channel-first ``(C, N)`` float32 array to canonical stereo ``(2, N)``."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        data = np.vstack([data, data])
    elif data.ndim == 2:
        if data.shape[0] == 1:
            data = np.vstack([data, data])
        elif data.shape[0] != CHANNELS:
            raise ValueError(f"Expected 1 or 2 channels, got {data.shape[0]}")
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got {data.ndim}D")
    return np.ascontiguousarray(data, dtype=np.float32)


class AudioStreamReader:
    """Constant-memory streaming audio reader with on-the-fly resampling.

    Uses ``pedalboard.io.AudioFile`` (and ``resampled_to()``) for native formats
    (WAV, FLAC, MP3, OGG, AIFF, and M4A/AAC on macOS), and falls back to a
    streaming ``ffmpeg`` stdout pipe for M4A/AAC on platforms without native
    Pedalboard decoding.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        target_sample_rate: int = SAMPLE_RATE,
        resampling_quality: Any | None = None,
        allow_ffmpeg: bool = False,
    ) -> None:
        if (
            isinstance(target_sample_rate, bool)
            or not isinstance(target_sample_rate, int)
            or target_sample_rate <= 0
        ):
            raise ValueError(
                f"target_sample_rate must be a positive integer, got {target_sample_rate!r}"
            )

        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"Audio file not found: {self._path}")

        self._target_sample_rate = int(target_sample_rate)
        self._allow_ffmpeg = bool(allow_ffmpeg)
        self._frames_read: int = 0
        self._closed: bool = False
        self._eof: bool = False
        self._backend: Literal["pedalboard", "ffmpeg"] = "pedalboard"
        self._raw_file: Any | None = None
        self._reader: Any | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._source_sample_rate: int = self._target_sample_rate
        self._source_channels: int = CHANNELS
        self._frames: int | None = None

        try:
            raw_file = pb_io.AudioFile(str(self._path), "r")
        except Exception:
            if not _is_m4a_or_aac_file(self._path):
                raise
            self._open_ffmpeg_pipe()
            return

        try:
            src_ch = int(raw_file.num_channels)
            if src_ch not in (1, 2):
                raise ValueError(f"Expected 1 or 2 channels, got {src_ch}")
            src_sr = round(float(raw_file.samplerate))
            self._source_sample_rate = src_sr
            self._source_channels = src_ch
            self._raw_file = raw_file
            if src_sr != self._target_sample_rate:
                if resampling_quality is not None:
                    reader = raw_file.resampled_to(
                        self._target_sample_rate, quality=resampling_quality
                    )
                else:
                    reader = raw_file.resampled_to(self._target_sample_rate)
            else:
                reader = raw_file
            self._reader = reader
            try:
                self._frames = int(reader.frames)
            except (AttributeError, RuntimeError, ValueError):
                self._frames = None
        except Exception:
            raw_file.close()
            raise

    def _open_ffmpeg_pipe(self) -> None:
        if not self._allow_ffmpeg:
            raise RuntimeError(
                f"Cannot decode {self._path.name!r} natively with Pedalboard; optional host "
                "'ffmpeg' fallback is disabled by default (ADR 0012). Pass allow_ffmpeg=True "
                "to opt into host ffmpeg decoding, or use a native format "
                "(WAV, FLAC, AIFF, OGG, MP3)."
            )
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "Optional host 'ffmpeg' executable not found on PATH; required only for opt-in "
                ".m4a/.aac decoding on this platform. Ensure 'ffmpeg' is installed and available "
                "on PATH, or use a native format (WAV, FLAC, AIFF, OGG, MP3)."
            )
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(self._path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(self._target_sample_rate),
            "-ac",
            str(CHANNELS),
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._backend = "ffmpeg"
        self._source_sample_rate = self._target_sample_rate
        self._source_channels = CHANNELS
        self._frames = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> int:
        return self._target_sample_rate

    @property
    def source_sample_rate(self) -> int:
        return self._source_sample_rate

    @property
    def num_channels(self) -> int:
        return CHANNELS

    @property
    def source_channels(self) -> int:
        return self._source_channels

    @property
    def frames(self) -> int | None:
        return self._frames

    @property
    def frames_read(self) -> int:
        return self._frames_read

    @property
    def backend(self) -> Literal["pedalboard", "ffmpeg"]:
        return self._backend

    @property
    def closed(self) -> bool:
        return self._closed

    def read_array(self, num_frames: int) -> np.ndarray:
        """Read up to ``num_frames`` frames as a canonical stereo ``(2, M)`` float32 array."""
        if self._closed:
            raise ValueError("I/O operation on closed AudioStreamReader")
        if (
            isinstance(num_frames, bool)
            or not isinstance(num_frames, int)
            or num_frames < 0
        ):
            raise ValueError(
                f"num_frames must be a non-negative integer, got {num_frames!r}"
            )
        if num_frames == 0 or self._eof:
            return np.zeros((CHANNELS, 0), dtype=np.float32)

        if self._backend == "pedalboard":
            assert self._reader is not None
            raw = self._reader.read(num_frames)
            if raw.shape[1] == 0:
                self._eof = True
                return np.zeros((CHANNELS, 0), dtype=np.float32)
            out = _normalize_channels(raw)
            self._frames_read += int(out.shape[1])
            return out

        assert self._proc is not None and self._proc.stdout is not None
        byte_count = num_frames * _BYTES_PER_F32_STEREO_FRAME
        raw_bytes = self._proc.stdout.read(byte_count)
        usable = (
            len(raw_bytes) // _BYTES_PER_F32_STEREO_FRAME
        ) * _BYTES_PER_F32_STEREO_FRAME
        if usable == 0:
            self._eof = True
            stderr_bytes = (
                self._proc.stderr.read() if self._proc.stderr is not None else b""
            )
            rc = self._proc.wait()
            if rc != 0:
                err = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg audio decoding failed (exit {rc}): {err}")
            return np.zeros((CHANNELS, 0), dtype=np.float32)

        interleaved = np.frombuffer(raw_bytes[:usable], dtype="<f4").reshape(
            -1, CHANNELS
        )
        out = np.ascontiguousarray(interleaved.T, dtype=np.float32)
        self._frames_read += int(out.shape[1])
        return out

    def read(self, num_frames: int) -> AudioBuffer:
        """Read up to ``num_frames`` frames as a canonical 48 kHz stereo ``AudioBuffer``."""
        if self._target_sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"AudioStreamReader.read() requires target_sample_rate={SAMPLE_RATE} to return "
                f"AudioBuffer (got {self._target_sample_rate}); use read_array() instead."
            )
        arr = self.read_array(num_frames)
        if arr.shape[1] == 0:
            return AudioBuffer.silence(0)
        return AudioBuffer(arr)

    def iter_chunks(self, chunk_frames: int = SAMPLE_RATE) -> Iterator[AudioBuffer]:
        """Yield consecutive ``AudioBuffer`` chunks of up to ``chunk_frames`` samples."""
        if (
            isinstance(chunk_frames, bool)
            or not isinstance(chunk_frames, int)
            or chunk_frames <= 0
        ):
            raise ValueError(
                f"chunk_frames must be a positive integer, got {chunk_frames!r}"
            )
        while True:
            chunk = self.read(chunk_frames)
            if chunk.num_samples == 0:
                break
            yield chunk

    def read_all(self, chunk_frames: int = SAMPLE_RATE) -> AudioBuffer:
        """Read the entire remaining stream into a single canonical ``AudioBuffer``."""
        chunks = [chunk.data for chunk in self.iter_chunks(chunk_frames)]
        if not chunks:
            return AudioBuffer.silence(0)
        if len(chunks) == 1:
            return AudioBuffer(chunks[0])
        return AudioBuffer(
            np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)
        )

    def close(self) -> None:
        """Close the underlying file or ffmpeg subprocess."""
        if self._closed:
            return
        self._closed = True
        if self._reader is not None and self._reader is not self._raw_file:
            with contextlib.suppress(Exception):
                self._reader.close()
        if self._raw_file is not None:
            with contextlib.suppress(Exception):
                self._raw_file.close()
        self._reader = None
        self._raw_file = None

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    proc.stdout.close()
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    proc.stderr.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class AudioStreamWriter:
    """Constant-memory streaming audio writer backed by ``pedalboard.io.AudioFile``.

    Supports streaming writes for WAV, FLAC, MP3, OGG, and AIFF natively via
    ``pedalboard.io.AudioFile``, and streaming M4A writes via an ``ffmpeg``
    stdin pipe.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = CHANNELS,
        format: ExportFormat | str | None = None,
        quality: str | float | None = None,
    ) -> None:
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            raise ValueError(
                f"sample_rate must be a positive integer, got {sample_rate!r}"
            )
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels not in (1, 2)
        ):
            raise ValueError(f"num_channels must be 1 or 2, got {num_channels!r}")

        self._path = Path(path)
        self._sample_rate = int(sample_rate)
        self._num_channels = int(num_channels)
        self._frames_written: int = 0
        self._closed: bool = False
        self._backend: Literal["pedalboard", "ffmpeg"] = "pedalboard"
        self._file: Any | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._resampler: soxr.ResampleStream | None = None
        self._resampler_in_rate: int | None = None
        self._input_mode: Literal["buffer", "array"] | None = None

        fmt = (
            ExportFormat.parse(format)
            if format is not None
            else ExportFormat.from_path(self._path)
        )
        self._format = fmt

        if fmt == ExportFormat.M4A:
            bitrate = str(quality) if quality is not None else "320k"
            ffmpeg_bin = validate_m4a_export(bitrate=bitrate, codec="aac")
            self._path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(self._sample_rate),
                "-ac",
                str(self._num_channels),
                "-i",
                "pipe:0",
                "-c:a",
                "aac",
                "-b:a",
                bitrate,
                "-aac_pns",
                "0",
                "-movflags",
                "+faststart",
                "-f",
                "ipod",
                str(self._path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._backend = "ffmpeg"
        else:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                "samplerate": self._sample_rate,
                "num_channels": self._num_channels,
            }
            if format is not None:
                kwargs["format"] = fmt.value
            if quality is not None:
                kwargs["quality"] = quality
            self._file = pb_io.AudioFile(str(self._path), "w", **kwargs)
            self._backend = "pedalboard"

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def num_channels(self) -> int:
        return self._num_channels

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def backend(self) -> Literal["pedalboard", "ffmpeg"]:
        return self._backend

    @property
    def closed(self) -> bool:
        return self._closed

    def _write_frames(self, arr: np.ndarray) -> int:
        n = int(arr.shape[1])
        if n == 0:
            return 0
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self._backend == "pedalboard":
            assert self._file is not None
            self._file.write(arr)
        else:
            assert self._proc is not None and self._proc.stdin is not None
            pcm = np.ascontiguousarray(arr.T, dtype="<f4").tobytes()
            self._proc.stdin.write(pcm)
        self._frames_written += n
        return n

    def write(self, audio: AudioBuffer | np.ndarray) -> int:
        """Write an ``AudioBuffer`` or channel-first ``(C, N)`` float32 array chunk.

        When an ``AudioBuffer`` has ``sample_rate != self.sample_rate``, chunks are
        resampled in constant memory via a stateful ``soxr.ResampleStream`` (``VHQ``)
        and trailing frames are flushed on :meth:`close`.
        """
        if self._closed:
            raise ValueError("I/O operation on closed AudioStreamWriter")
        needs_resample = False
        in_rate = self._sample_rate
        if isinstance(audio, AudioBuffer):
            in_rate = int(audio.sample_rate)
            needs_resample = in_rate != self._sample_rate
            if needs_resample:
                if self._input_mode == "array":
                    raise ValueError(
                        "Cannot mix AudioBuffer inputs requiring resampling with raw "
                        "np.ndarray writes on the same AudioStreamWriter instance."
                    )
                if (
                    self._resampler_in_rate is not None
                    and self._resampler_in_rate != in_rate
                ):
                    raise ValueError(
                        f"Cannot change AudioBuffer sample_rate mid-stream "
                        f"({self._resampler_in_rate} Hz -> {in_rate} Hz)."
                    )
                self._input_mode = "buffer"
            else:
                if self._resampler is not None:
                    raise ValueError(
                        f"Cannot change AudioBuffer sample_rate mid-stream "
                        f"({self._resampler_in_rate} Hz -> {in_rate} Hz)."
                    )
                if self._input_mode is None:
                    self._input_mode = "buffer"
            arr = audio.data
        else:
            if self._resampler is not None:
                raise ValueError(
                    "Cannot mix raw np.ndarray writes with resampled AudioBuffer "
                    "writes on the same AudioStreamWriter instance."
                )
            self._input_mode = "array"
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            elif arr.ndim != 2:
                raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D")

        if arr.shape[0] != self._num_channels:
            if arr.shape[0] == 1 and self._num_channels == 2:
                arr = np.vstack([arr, arr])
            else:
                raise ValueError(
                    f"Expected {self._num_channels} channel(s), got {arr.shape[0]}"
                )

        if int(arr.shape[1]) == 0:
            return 0

        if needs_resample:
            if self._resampler is None:
                self._resampler = soxr.ResampleStream(
                    in_rate,
                    self._sample_rate,
                    self._num_channels,
                    dtype="float32",
                    quality="VHQ",
                )
                self._resampler_in_rate = in_rate
            frames_ch = np.ascontiguousarray(arr.T, dtype=np.float32)
            resampled = self._resampler.resample_chunk(frames_ch, last=False)
            if resampled.ndim == 1:
                resampled = resampled[:, np.newaxis]
            if resampled.shape[0] == 0:
                return 0
            return self._write_frames(
                np.ascontiguousarray(resampled.T, dtype=np.float32)
            )

        return self._write_frames(arr)

    def flush(self) -> None:
        if self._closed:
            raise ValueError("I/O operation on closed AudioStreamWriter")
        if self._file is not None:
            self._file.flush()
        elif self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.flush()

    def close(self) -> None:
        """Flush any resampler state and close the underlying output stream."""
        if self._closed:
            return
        try:
            if self._resampler is not None:
                resampler = self._resampler
                self._resampler = None
                tail = resampler.resample_chunk(
                    np.empty((0, self._num_channels), dtype=np.float32),
                    last=True,
                )
                if tail.ndim == 1:
                    tail = tail[:, np.newaxis]
                if tail.shape[0] > 0:
                    self._write_frames(np.ascontiguousarray(tail.T, dtype=np.float32))
        finally:
            self._closed = True
            if self._file is not None:
                f = self._file
                self._file = None
                f.close()
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
                if proc.stderr is not None:
                    with contextlib.suppress(Exception):
                        proc.stderr.close()
                rc = proc.wait()
                if rc != 0:
                    err = stderr_bytes.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"ffmpeg .m4a encoding failed (exit {rc}): {err}"
                    )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def read_audio_file(
    path: str | Path,
    *,
    chunk_frames: int = SAMPLE_RATE,
    allow_ffmpeg: bool = False,
) -> AudioBuffer:
    """Decode any supported audio file into a canonical 48 kHz stereo ``AudioBuffer``."""
    with AudioStreamReader(
        path,
        target_sample_rate=SAMPLE_RATE,
        allow_ffmpeg=allow_ffmpeg,
    ) as reader:
        return reader.read_all(chunk_frames=chunk_frames)


__all__ = [
    "AudioStreamReader",
    "AudioStreamWriter",
    "read_audio_file",
]
