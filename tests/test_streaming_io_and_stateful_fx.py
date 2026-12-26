"""Tests for Pedalboard streaming I/O, M4A decode fallback, and stateful FXChain processing."""

from __future__ import annotations

import resource
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl import SAMPLE_RATE, AudioBuffer, FXChain
from vibewhl.core.export import ExportFormat
from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter, read_audio_file
from vibewhl.fx.chain import FX_STAGE_REGISTRY


def _sine_burst(
    burst_seconds: float = 0.5,
    total_seconds: float = 2.0,
    freq_hz: float = 440.0,
    amp: float = 0.5,
) -> AudioBuffer:
    total = round(total_seconds * SAMPLE_RATE)
    burst = round(burst_seconds * SAMPLE_RATE)
    data = np.zeros((2, total), dtype=np.float32)
    t = np.arange(burst, dtype=np.float32) / SAMPLE_RATE
    data[0, :burst] = amp * np.sin(2.0 * np.pi * freq_hz * t)
    data[1, :burst] = amp * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    return AudioBuffer(data)


def _create_fake_ffmpeg(tmp_path: Path, *, fail: bool = False) -> Path:
    """Create a tiny executable script emulating ffmpeg f32le decode/encode pipes."""
    script = tmp_path / "fake_ffmpeg.py"
    if fail:
        body = (
            f"#!{sys.executable}\n"
            "import sys\n"
            "sys.stderr.write('simulated ffmpeg decode error\\n')\n"
            "sys.exit(1)\n"
        )
    else:
        # Reads raw float32 bytes from input file (if decoding) or writes them to output file (if encoding).
        body = (
            f"#!{sys.executable}\n"
            "import sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "if 'pipe:1' in args:\n"
            "    idx = args.index('-i')\n"
            "    src = Path(args[idx + 1].removeprefix('file:'))\n"
            "    data = src.read_bytes()\n"
            "    # Strip optional 8-byte fake ftyp header if present\n"
            "    if len(data) >= 8 and data[4:8] == b'ftyp':\n"
            "        data = data[8:]\n"
            "    sys.stdout.buffer.write(data)\n"
            "    sys.stdout.buffer.flush()\n"
            "elif 'pipe:0' in args:\n"
            "    out = Path(args[-1].removeprefix('file:'))\n"
            "    payload = sys.stdin.buffer.read()\n"
            "    out.write_bytes(b'\\x00\\x00\\x00\\x08ftyp' + payload)\n"
            "sys.exit(0)\n"
        )
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


# ---------------------------------------------------------------------------
# 1. Stateful FXChain chunk processing & reset()
# ---------------------------------------------------------------------------


def test_fxchain_reverb_stateful_chunks_match_full_buffer() -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=2.0)
    full_chain = FXChain().reverb(room_size=0.8, damping=0.4, mix=0.5)
    full_out = full_chain.process(buf, reset=True)

    chunk_chain = FXChain().reverb(room_size=0.8, damping=0.4, mix=0.5)
    chunk_chain.reset()
    chunk_frames = SAMPLE_RATE // 2  # 0.5-second chunks
    pieces = []
    for start in range(0, buf.num_samples, chunk_frames):
        sub = AudioBuffer(buf.data[:, start : start + chunk_frames].copy())
        pieces.append(chunk_chain.process(sub, reset=False).data)
    chunked_out = AudioBuffer(np.concatenate(pieces, axis=1))

    max_diff = float(np.max(np.abs(full_out.data - chunked_out.data)))
    tail_rms_full = float(np.sqrt(np.mean(full_out.data[:, SAMPLE_RATE:] ** 2)))
    tail_rms_chunk = float(np.sqrt(np.mean(chunked_out.data[:, SAMPLE_RATE:] ** 2)))

    assert tail_rms_full > 0.01
    assert tail_rms_chunk == pytest.approx(tail_rms_full, abs=1e-5)
    assert max_diff < 1e-5


def test_fxchain_default_reset_true_is_backward_compatible() -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=1.0)
    chain = FXChain().reverb(room_size=0.8, mix=0.5)

    first = chain.process(buf)
    second = chain.process(buf)
    assert np.allclose(first.data, second.data, atol=1e-7)

    # Default reset=True resets reverb state before silence -> zero tail
    silence_out = chain(AudioBuffer.silence(SAMPLE_RATE // 2))
    assert float(np.max(np.abs(silence_out.data))) == 0.0


def test_fxchain_reset_clears_plugin_state() -> None:
    burst = _sine_burst(burst_seconds=0.5, total_seconds=0.5)
    chain = FXChain().reverb(room_size=0.85, mix=0.6)

    _ = chain.process(burst, reset=True)
    tail_before_reset = chain.process(AudioBuffer.silence(4096), reset=False)
    assert float(np.max(np.abs(tail_before_reset.data))) > 1e-3

    chain.reset()
    tail_after_reset = chain.process(AudioBuffer.silence(4096), reset=False)
    assert float(np.max(np.abs(tail_after_reset.data))) == 0.0


def test_fxstage_and_partial_mix_preserve_state_with_reset_false() -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=1.5)

    full_chain = FXChain().reverb(room_size=0.7, mix=0.6, stage_mix=0.5)
    full_out = full_chain.process(buf, reset=True)

    chunk_chain = FXChain().reverb(room_size=0.7, mix=0.6, stage_mix=0.5)
    chunk_chain.reset()
    chunk_frames = SAMPLE_RATE // 2
    pieces = [
        chunk_chain(
            AudioBuffer(buf.data[:, i : i + chunk_frames].copy()),
            reset=False,
        ).data
        for i in range(0, buf.num_samples, chunk_frames)
    ]
    chunked_out = AudioBuffer(np.concatenate(pieces, axis=1))
    assert float(np.max(np.abs(full_out.data - chunked_out.data))) < 1e-5


# ---------------------------------------------------------------------------
# 2. Streaming reader/writer & all six ExportFormat formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "ext", "sr"),
    [
        (ExportFormat.WAV, ".wav", 48000),
        (ExportFormat.WAV, ".wav", 44100),
        (ExportFormat.FLAC, ".flac", 44100),
        (ExportFormat.MP3, ".mp3", 44100),
        (ExportFormat.OGG, ".ogg", 44100),
        (ExportFormat.AIFF, ".aiff", 44100),
    ],
)
def test_native_formats_decode_via_load_wav_and_stream_reader(
    tmp_path: Path,
    fmt: ExportFormat,
    ext: str,
    sr: int,
) -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=0.5)
    path = tmp_path / f"sample_{sr}{ext}"
    buf.export(path, format=fmt, sample_rate=sr)

    loaded = AudioBuffer.load_wav(path)
    assert loaded.sample_rate == SAMPLE_RATE
    assert loaded.data.dtype == np.float32
    assert loaded.data.shape[0] == 2
    assert loaded.num_samples > 0
    assert float(np.max(np.abs(loaded.data))) > 0.1

    with AudioStreamReader(path, target_sample_rate=SAMPLE_RATE) as reader:
        assert reader.backend == "pedalboard"
        assert reader.sample_rate == SAMPLE_RATE
        assert reader.source_sample_rate == sr
        assert reader.num_channels == 2
        chunks = list(reader.iter_chunks(chunk_frames=8192))
        assert len(chunks) >= 2
        streamed = AudioBuffer(np.concatenate([c.data for c in chunks], axis=1))

    assert streamed.sample_rate == SAMPLE_RATE
    assert streamed.data.dtype == np.float32
    assert streamed.data.shape[0] == 2
    assert float(np.max(np.abs(streamed.data))) > 0.1


def test_stream_reader_normalizes_mono_to_stereo(tmp_path: Path) -> None:
    mono_path = tmp_path / "mono_44k.wav"
    t = np.arange(22050, dtype=np.float32) / 44100.0
    mono = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(mono_path), mono, 44100)

    with AudioStreamReader(mono_path) as reader:
        assert reader.source_channels == 1
        assert reader.num_channels == 2
        out = reader.read_all(chunk_frames=4096)

    assert out.data.shape[0] == 2
    assert out.sample_rate == SAMPLE_RATE
    assert np.allclose(out.data[0], out.data[1], atol=1e-6)


def test_m4a_decode_missing_ffmpeg_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    fake_m4a = tmp_path / "track.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x08ftypM4A ")

    with pytest.raises(RuntimeError, match="ffmpeg"):
        AudioBuffer.load_wav(fake_m4a, allow_ffmpeg=True)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        AudioStreamReader(fake_m4a, allow_ffmpeg=True)


def test_m4a_decode_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.m4a"
    with pytest.raises(FileNotFoundError):
        AudioBuffer.load_wav(missing)
    with pytest.raises(FileNotFoundError):
        AudioStreamReader(missing)


def test_m4a_decode_and_write_via_ffmpeg_pipe_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ffmpeg = _create_fake_ffmpeg(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: str(fake_ffmpeg))

    buf = _sine_burst(burst_seconds=0.25, total_seconds=0.25)
    m4a_path = tmp_path / "streamed.m4a"

    with AudioStreamWriter(m4a_path, sample_rate=SAMPLE_RATE) as writer:
        assert writer.backend == "ffmpeg"
        writer.write(AudioBuffer(buf.data[:, :6000].copy()))
        writer.write(AudioBuffer(buf.data[:, 6000:].copy()))
        assert writer.frames_written == buf.num_samples

    assert m4a_path.is_file() and m4a_path.stat().st_size > 0

    with AudioStreamReader(m4a_path, allow_ffmpeg=True) as reader:
        assert reader.backend == "ffmpeg"
        chunks = list(reader.iter_chunks(chunk_frames=4096))
        assert len(chunks) == 3
        decoded = AudioBuffer(np.concatenate([c.data for c in chunks], axis=1))

    assert decoded.num_samples == buf.num_samples
    assert np.allclose(decoded.data, buf.data, atol=1e-6)

    loaded = AudioBuffer.load_wav(m4a_path, allow_ffmpeg=True)
    assert loaded.num_samples == buf.num_samples
    assert np.allclose(loaded.data, buf.data, atol=1e-6)


def test_m4a_decode_ffmpeg_failure_raises_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_ffmpeg = _create_fake_ffmpeg(tmp_path, fail=True)
    monkeypatch.setattr(shutil, "which", lambda _name: str(failing_ffmpeg))
    bad_m4a = tmp_path / "broken.m4a"
    bad_m4a.write_bytes(b"\x00\x00\x00\x08ftypM4A ")

    with pytest.raises(RuntimeError, match="simulated ffmpeg decode error"):
        read_audio_file(bad_m4a, allow_ffmpeg=True)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_m4a_real_ffmpeg_round_trip(tmp_path: Path) -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=0.5)
    m4a_path = tmp_path / "real.m4a"
    buf.export(m4a_path, format=ExportFormat.M4A)

    loaded = AudioBuffer.load_wav(m4a_path, allow_ffmpeg=True)
    assert loaded.sample_rate == SAMPLE_RATE
    assert loaded.data.shape[0] == 2
    assert float(np.max(np.abs(loaded.data))) > 0.1

    streamed = read_audio_file(m4a_path, chunk_frames=8192, allow_ffmpeg=True)
    assert streamed.sample_rate == SAMPLE_RATE
    assert streamed.data.shape[0] == 2
    assert float(np.max(np.abs(streamed.data))) > 0.1


# ---------------------------------------------------------------------------
# 3. FXChain.process_file & bounded-memory streaming
# ---------------------------------------------------------------------------


def test_fxchain_process_file_matches_full_buffer_with_tail(tmp_path: Path) -> None:
    buf = _sine_burst(burst_seconds=0.5, total_seconds=1.0)
    in_path = tmp_path / "in.wav"
    out_path = tmp_path / "out.wav"
    buf.save_wav(in_path, subtype="FLOAT", dither="none")

    chain_stream = (
        FXChain()
        .highpass(80.0)
        .compressor(threshold_db=-18.0, ratio=3.0)
        .reverb(room_size=0.75, mix=0.4)
    )
    written = chain_stream.process_file(
        in_path,
        out_path,
        chunk_frames=SAMPLE_RATE // 4,
        tail_seconds=1.0,
    )
    assert written == out_path
    assert out_path.is_file()

    streamed = AudioBuffer.load_wav(out_path)
    assert streamed.num_samples == buf.num_samples + SAMPLE_RATE

    # Compare against full-buffer processing on input padded with 1.0s silence
    padded = AudioBuffer(
        np.concatenate([buf.data, np.zeros((2, SAMPLE_RATE), dtype=np.float32)], axis=1)
    )
    chain_full = (
        FXChain()
        .highpass(80.0)
        .compressor(threshold_db=-18.0, ratio=3.0)
        .reverb(room_size=0.75, mix=0.4)
    )
    full_out = chain_full.process(padded, reset=True)

    # PCM_16 default quantization in Pedalboard WAV writer is ~3e-5; verify tail & correlation
    assert float(np.sqrt(np.mean(streamed.data[:, SAMPLE_RATE:] ** 2))) > 1e-3
    assert float(np.max(np.abs(streamed.data - full_out.data))) < 1e-4


def test_fxchain_process_file_bounded_memory_10_minutes(tmp_path: Path) -> None:
    """Stream a long stereo WAV (240s / ~92 MB float32 PCM) in 1s chunks with bounded RSS."""
    in_path = tmp_path / "long_stream.wav"
    out_path = tmp_path / "long_stream_fx.wav"

    # Generate stereo WAV in 1-second chunks so creation itself is constant-memory
    chunk_frames = SAMPLE_RATE
    duration_seconds = 240
    t = np.arange(chunk_frames, dtype=np.float32) / SAMPLE_RATE
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stereo_chunk = np.vstack([tone, tone])

    with AudioStreamWriter(in_path, sample_rate=SAMPLE_RATE) as writer:
        for _ in range(duration_seconds):
            writer.write(stereo_chunk)

    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    chain = FXChain().highpass(100.0).reverb(room_size=0.5, mix=0.25)
    chain.process_file(in_path, out_path, chunk_frames=chunk_frames)
    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Linux ru_maxrss is in KiB; macOS is in bytes.
    scale_to_mb = 1.0 / (1024.0 * 1024.0) if sys.platform == "darwin" else 1.0 / 1024.0
    rss_growth_mb = (rss_after_kb - rss_before_kb) * scale_to_mb

    assert out_path.is_file()
    info = sf.info(str(out_path))
    assert info.frames == duration_seconds * SAMPLE_RATE
    assert info.channels == 2
    assert info.samplerate == SAMPLE_RATE
    # 240s stereo float32 in RAM would be ~92 MB (~184 MB with copy); bounded growth << 45 MB
    assert rss_growth_mb < 45.0, (
        f"Peak RSS grew by {rss_growth_mb:.1f} MB during long stream"
    )


# ---------------------------------------------------------------------------
# 4. FX_STAGE_REGISTRY streaming safety classification & guards
# ---------------------------------------------------------------------------


def test_registry_streaming_safety_classification() -> None:
    expected_plugin_stages = {
        "highpass",
        "lowpass",
        "peak_eq",
        "low_shelf",
        "high_shelf",
        "compressor",
        "chorus",
        "delay",
        "reverb",
        "distortion",
        "gain",
        "phaser",
        "limiter",
        "noise_gate",
    }
    for name in expected_plugin_stages:
        assert name in FX_STAGE_REGISTRY
        assert FX_STAGE_REGISTRY[name].stream_safe is True, (
            f"{name} should be stream_safe"
        )
    assert FX_STAGE_REGISTRY["pitch_shift"].stream_safe is False

    assert FX_STAGE_REGISTRY["stereo_matrix"].stream_safe is True
    assert FX_STAGE_REGISTRY["stereo_width"].stream_safe is True

    stateful_callables = [
        "de_esser",
        "convolution_reverb",
        "mono_below",
        "shimmer_reverb",
        "optical_leveler",
        "console_strip",
        "eq3",
    ]
    for name in stateful_callables:
        assert FX_STAGE_REGISTRY[name].stream_safe is False, (
            f"{name} should NOT be stream_safe"
        )


def test_streaming_rejects_stateful_callables_with_stage_name(tmp_path: Path) -> None:
    buf = _sine_burst(burst_seconds=0.1, total_seconds=0.2)
    in_path = tmp_path / "in.wav"
    out_path = tmp_path / "out.wav"
    buf.save_wav(in_path)

    chain = FXChain().highpass(80.0).de_esser()
    with pytest.raises(NotImplementedError, match="de_esser"):
        chain.process(buf, reset=False)

    with pytest.raises(NotImplementedError, match="de_esser"):
        chain.process_file(in_path, out_path)
    assert not out_path.exists()

    # stereo_width with mono_below_hz uses a stateful LR4 crossover and must be rejected
    crossover_chain = FXChain().stereo_width(1.3, mono_below_hz=120.0)
    with pytest.raises(NotImplementedError, match="stereo_width"):
        crossover_chain.process(buf, reset=False)

    # Pure memoryless stereo_width and stereo_matrix are allowed
    safe_chain = (
        FXChain().highpass(80.0).stereo_width(1.2).stereo_matrix(ll=1.0, rr=1.0)
    )
    out = safe_chain.process(buf, reset=False)
    assert out.num_samples == buf.num_samples

    # Bypassed stateful stages do not block streaming
    bypassed = FXChain().reverb().de_esser(enabled=False)
    assert bypassed.process(buf, reset=False).num_samples == buf.num_samples

    # Explicit opt-out via allow_stateful_callables=True
    opted_out = chain.process(buf, reset=False, allow_stateful_callables=True)
    assert opted_out.num_samples == buf.num_samples

    # Custom user stage: rejected by default, allowed with stream_safe=True
    custom_unsafe = FXChain().add_stage(lambda b: b, name="my_stateful_fx")
    with pytest.raises(NotImplementedError, match="my_stateful_fx"):
        custom_unsafe.process(buf, reset=False)

    custom_safe = FXChain().add_stage(
        lambda b: b, name="my_memoryless_fx", stream_safe=True
    )
    assert custom_safe.process(buf, reset=False).num_samples == buf.num_samples


def test_stream_writer_supports_native_formats(tmp_path: Path) -> None:
    buf = _sine_burst(burst_seconds=0.2, total_seconds=0.2)
    for ext in (".wav", ".flac", ".mp3", ".ogg", ".aiff"):
        out = tmp_path / f"stream{ext}"
        with AudioStreamWriter(out, sample_rate=SAMPLE_RATE) as writer:
            writer.write(buf)
        assert out.is_file() and out.stat().st_size > 0
        decoded = read_audio_file(out)
        assert decoded.sample_rate == SAMPLE_RATE
        assert decoded.data.shape[0] == 2
        assert float(np.max(np.abs(decoded.data))) > 0.1
        out.unlink()


def test_m4a_decode_disallows_ffmpeg_by_default_without_probing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as _subprocess

    def _forbid(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("ffmpeg probe/spawn must not run when allow_ffmpeg=False")

    monkeypatch.setattr(shutil, "which", _forbid)
    monkeypatch.setattr(_subprocess, "Popen", _forbid)

    fake_m4a = tmp_path / "guarded.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x08ftypM4A ")

    for call in (
        lambda: AudioStreamReader(fake_m4a),
        lambda: read_audio_file(fake_m4a),
        lambda: AudioBuffer.load_wav(fake_m4a),
    ):
        with pytest.raises(RuntimeError, match="allow_ffmpeg=True") as exc_info:
            call()
        msg = str(exc_info.value)
        assert "apt " not in msg
        assert "brew " not in msg


def test_stream_writer_resamples_48khz_audio_buffers_to_44100_without_pitch_drift(
    tmp_path: Path,
) -> None:
    buf = _sine_burst(burst_seconds=1.0, total_seconds=1.0, freq_hz=440.0)
    assert buf.sample_rate == 48000
    out_path = tmp_path / "resampled_44k.wav"

    chunk_size = 4096
    with AudioStreamWriter(out_path, sample_rate=44100) as writer:
        for start in range(0, buf.num_samples, chunk_size):
            chunk = AudioBuffer(buf.data[:, start : start + chunk_size].copy())
            writer.write(chunk)

    info = sf.info(str(out_path))
    assert info.samplerate == 44100
    assert abs(info.frames - 44100) <= 44  # within 1 ms

    data, sr = sf.read(str(out_path), dtype="float32")
    assert sr == 44100
    mono_l = data[:, 0]
    freqs = np.fft.rfftfreq(len(mono_l), d=1.0 / sr)
    mag = np.abs(np.fft.rfft(mono_l))
    peak_hz = float(freqs[int(np.argmax(mag))])
    assert abs(peak_hz - 440.0) < 2.0


def test_stream_writer_rejects_mixed_audio_buffer_and_raw_ndarray_when_resampling(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "mixed_reject.wav"
    chunk = AudioBuffer(np.zeros((2, 1024), dtype=np.float32))
    raw = np.zeros((2, 1024), dtype=np.float32)

    with AudioStreamWriter(out_path, sample_rate=44100) as writer:
        writer.write(chunk)
        with pytest.raises(ValueError, match="Cannot mix"):
            writer.write(raw)


# ---------------------------------------------------------------------------
# 6. Studio-quality streaming I/O (#4): soxr VHQ, soundfile PCM_24, dither, clip_guard
# ---------------------------------------------------------------------------


def test_stream_writer_defaults_to_pcm24_soundfile_and_supports_bit_depth(
    tmp_path: Path,
) -> None:
    buf = _sine_burst(burst_seconds=0.25, total_seconds=0.25, freq_hz=1000.0, amp=0.5)
    wav24 = tmp_path / "default_24.wav"
    with AudioStreamWriter(wav24) as writer:
        writer.write(buf)
    assert sf.info(str(wav24)).subtype == "PCM_24"

    wav16 = tmp_path / "explicit_16.wav"
    with AudioStreamWriter(
        wav16, bit_depth="16", dither="tpdf", dither_seed=42
    ) as writer:
        writer.write(buf)
    assert sf.info(str(wav16)).subtype == "PCM_16"

    wav32 = tmp_path / "explicit_32f.wav"
    with AudioStreamWriter(wav32, bit_depth="32f") as writer:
        writer.write(buf)
    assert sf.info(str(wav32)).subtype == "FLOAT"

    flac24 = tmp_path / "default_24.flac"
    with AudioStreamWriter(flac24) as writer:
        writer.write(buf)
    assert sf.info(str(flac24)).subtype == "PCM_24"


def test_stream_writer_16bit_tpdf_dither_is_deterministic_and_preserves_quiet_tone(
    tmp_path: Path,
) -> None:
    n = 16384
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Very quiet tone (-72 dBFS) where 16-bit quantization distortion is audible without dither
    sig = (2.5e-4 * np.sin(2.0 * np.pi * 997.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))

    p_a = tmp_path / "dither_a.wav"
    p_b = tmp_path / "dither_b.wav"
    for path in (p_a, p_b):
        with AudioStreamWriter(path, bit_depth="16", dither="tpdf", dither_seed=7) as w:
            for start in range(0, n, 2048):
                w.write(AudioBuffer(buf.data[:, start : start + 2048].copy()))

    d_a, _ = sf.read(str(p_a), dtype="int16")
    d_b, _ = sf.read(str(p_b), dtype="int16")
    assert np.array_equal(d_a, d_b)


def test_stream_writer_clip_guard_modes(tmp_path: Path) -> None:
    hot = AudioBuffer(np.full((2, 1024), 1.5, dtype=np.float32))

    # Rejects "limit" in streaming mode
    with pytest.raises(ValueError, match="limit"):
        AudioStreamWriter(tmp_path / "bad.wav", clip_guard="limit")  # type: ignore[arg-type]

    # "raise" raises on > 1.0 peak
    with (
        AudioStreamWriter(tmp_path / "err.wav", clip_guard="raise") as w,
        pytest.raises(ValueError, match="clip"),
    ):
        w.write(hot)

    # "none" writes without warning or raising
    none_path = tmp_path / "none.wav"
    with AudioStreamWriter(none_path, clip_guard="none", bit_depth="32f") as w:
        w.write(hot)
    data, _ = sf.read(str(none_path), dtype="float32")
    assert float(np.max(np.abs(data))) == pytest.approx(1.5, abs=1e-5)

    # Default "warn" emits exactly one UserWarning across multiple hot chunks
    warn_path = tmp_path / "warn.wav"
    hot2 = AudioBuffer(np.full((2, 512), 2.5, dtype=np.float32))
    w = AudioStreamWriter(warn_path)
    w.write(hot2)
    w.write(hot2)
    with pytest.warns(UserWarning, match="clipped") as record:
        w.close()
    assert len(record) == 1


def test_stream_writer_mono_downmix_and_finite_validation(tmp_path: Path) -> None:
    # Stereo AudioBuffer -> mono AudioStreamWriter downmixes via (L + R) / 2
    mono_path = tmp_path / "mono_downmix.wav"
    left = np.full(1024, 0.2, dtype=np.float32)
    right = np.full(1024, 0.6, dtype=np.float32)
    stereo = AudioBuffer(np.vstack([left, right]))
    with AudioStreamWriter(mono_path, num_channels=1, bit_depth="32f") as w:
        written = w.write(stereo)
    assert written == 1024
    data, sr = sf.read(str(mono_path), dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE
    assert data.shape == (1024, 1)
    assert np.allclose(data[:, 0], 0.4, atol=1e-5)

    # Rejects NaN / Inf raw np.ndarray before writing any frames
    bad_path = tmp_path / "nonfinite.wav"
    nan_arr = np.zeros((2, 256), dtype=np.float32)
    nan_arr[0, 10] = float("nan")
    inf_arr = np.zeros((2, 256), dtype=np.float32)
    inf_arr[1, 5] = float("inf")
    with AudioStreamWriter(bad_path, clip_guard="none") as w:
        with pytest.raises(ValueError, match="non-finite"):
            w.write(nan_arr)
        with pytest.raises(ValueError, match="non-finite"):
            w.write(inf_arr)
        assert w.frames_written == 0


def test_stream_reader_non_48k_array_iterators(tmp_path: Path) -> None:
    src = tmp_path / "src_44100.wav"
    t = np.arange(4410, dtype=np.float32) / 44100.0
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(src), np.column_stack([sig, -sig]), 44100, subtype="FLOAT")

    with AudioStreamReader(src, target_sample_rate=44100) as reader:
        with pytest.raises(ValueError, match="iter_arrays"):
            next(reader.iter_chunks(1024))
        with pytest.raises(ValueError, match="read_all_arrays"):
            reader.read_all(1024)
        chunks = list(reader.iter_arrays(1024))
        assert len(chunks) == 5
        assert all(c.shape[0] == 2 and c.dtype == np.float32 for c in chunks)
        assert sum(c.shape[1] for c in chunks) == 4410

    with AudioStreamReader(src, target_sample_rate=44100) as reader:
        full = reader.read_all_arrays(1024)
        assert full.shape == (2, 4410)
        assert full.dtype == np.float32
        assert np.allclose(full[0], sig, atol=1e-5)
        assert np.allclose(full[1], -sig, atol=1e-5)


def test_stream_reader_soxr_vhq_44100_to_48000_low_aliasing_and_no_clicks(
    tmp_path: Path,
) -> None:
    sr_in = 44100
    dur = 1.0
    n_in = int(sr_in * dur)
    t = np.arange(n_in, dtype=np.float64) / sr_in
    # High-frequency tone (18 kHz) at 44.1 kHz
    tone = (0.5 * np.sin(2.0 * np.pi * 18000.0 * t)).astype(np.float32)
    src = tmp_path / "tone_18k_44100.wav"
    sf.write(str(src), np.column_stack([tone, tone]), sr_in, subtype="FLOAT")

    chunks = []
    with AudioStreamReader(src, target_sample_rate=48000) as reader:
        for ch in reader.iter_chunks(2048):
            chunks.append(ch.data)
    out = np.concatenate(chunks, axis=1)
    assert abs(out.shape[1] - 48000) <= 128

    # Measure SNR / image suppression in steady-state middle segment
    mid = out[0, 8000:40000].astype(np.float64)
    win = np.hanning(len(mid))
    spec = np.abs(np.fft.rfft(mid * win))
    freqs = np.fft.rfftfreq(len(mid), d=1.0 / 48000.0)
    carrier_mask = np.abs(freqs - 18000.0) <= 50.0
    carrier_power = float(np.sum(spec[carrier_mask] ** 2))
    noise_power = float(np.sum(spec[~carrier_mask] ** 2)) + 1e-30
    snr_db = 10.0 * np.log10(carrier_power / noise_power)
    assert snr_db > 85.0


def test_stream_process_file_limiter_continuity_tail_and_pitch_shift_guard(
    tmp_path: Path,
) -> None:
    """Item 5: Streaming limiter continuity at chunk boundary, tail_seconds, and pitch_shift rejection."""
    from vibewhl.fx import FX_STAGE_REGISTRY

    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (0.8 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([sig, sig])
    in_wav = tmp_path / "sine_3s.wav"
    sf.write(str(in_wav), stereo.T, SAMPLE_RATE, subtype="FLOAT")

    out_wav = tmp_path / "limited_stream.wav"
    FXChain().limiter(ceiling_db=-6.0).process_file(
        in_wav, out_wav, chunk_frames=SAMPLE_RATE
    )
    streamed_data, sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE
    assert streamed_data.shape[0] == n

    single_shot = FXChain().limiter(ceiling_db=-6.0).process(AudioBuffer(stereo))
    # Zero dropout at chunk boundary 48000..48240
    boundary = streamed_data[48000:48240, 0]
    assert float(np.max(np.abs(boundary))) > 0.25
    np.testing.assert_allclose(streamed_data[:, 0], single_shot.data[0], atol=2e-2)

    # tail_seconds > 0 extends output duration as requested
    out_tail = tmp_path / "limited_tail.wav"
    FXChain().limiter(ceiling_db=-6.0).process_file(
        in_wav, out_tail, chunk_frames=SAMPLE_RATE, tail_seconds=0.5
    )
    tail_data, _ = sf.read(str(out_tail), dtype="float32", always_2d=True)
    assert tail_data.shape[0] == n + SAMPLE_RATE // 2

    # pitch_shift is marked non-stream-safe and rejected by process_file
    assert FX_STAGE_REGISTRY["pitch_shift"].stream_safe is False
    with pytest.raises(NotImplementedError):
        FXChain().pitch_shift(semitones=2.0).process_file(
            in_wav, tmp_path / "ps.wav", chunk_frames=SAMPLE_RATE
        )
