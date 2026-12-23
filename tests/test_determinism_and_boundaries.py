"""Regression tests for deterministic 16-bit exports, 48 kHz boundaries, and immutable AudioBuffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    Session,
    Timeline,
)
from vibewhl.core.export import (
    ExportConfig,
    ExportFormat,
    apply_tpdf_dither,
    export_buffer,
)
from vibewhl.core.sms_synth import (
    analyze_joint_stereo_sms,
    analyze_multires_sms,
    analyze_sms,
    synthesize_joint_stereo_sms,
    synthesize_multires_sms,
    synthesize_sms,
)


def _sine_buffer(
    seconds: float = 0.25, freq_hz: float = 440.0, amp: float = 0.3
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = amp * np.sin(2.0 * np.pi * freq_hz * t)
    right = amp * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    return AudioBuffer(np.vstack([left, right]).astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Deterministic 16-bit exports (dither_seed defaults to 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".wav", ".flac", ".aiff"])
def test_default_16bit_export_is_byte_identical_across_runs(
    tmp_path: Path, ext: str
) -> None:
    buf = _sine_buffer(0.25)
    p1 = tmp_path / f"run1{ext}"
    p2 = tmp_path / f"run2{ext}"
    p3 = tmp_path / f"run3{ext}"

    buf.export(p1, bit_depth=16)
    buf.export(p2, bit_depth=16)
    export_buffer(buf, p3, bit_depth=16)

    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    b3 = p3.read_bytes()
    assert b1 == b2
    assert b1 == b3


def test_session_render_16bit_export_config_is_byte_identical(tmp_path: Path) -> None:
    def _render_to(out_dir: Path) -> bytes:
        sess = Session(bpm=120.0, bars=0.5, title="Det16")
        sess.add_track("tone", _sine_buffer(1.0, freq_hz=440.0))
        bundle = sess.render(
            out_dir,
            target_lufs=-14.0,
            exports=[ExportConfig(format=ExportFormat.WAV, bit_depth=16)],
        )
        return bundle.exports["wav"].read_bytes()

    b1 = _render_to(tmp_path / "run1")
    b2 = _render_to(tmp_path / "run2")
    assert b1 == b2


def test_export_dither_seed_defaults_overrides_and_config_conflict(
    tmp_path: Path,
) -> None:
    assert ExportConfig().dither_seed == 0

    frames = np.zeros((4096, 2), dtype=np.float32)
    d1 = apply_tpdf_dither(frames, bit_depth=16)
    d2 = apply_tpdf_dither(frames, bit_depth=16)
    d3 = apply_tpdf_dither(frames, bit_depth=16, seed=99)
    assert np.array_equal(d1, d2)
    assert not np.array_equal(d1, d3)

    buf = AudioBuffer.silence(4096)
    p_default = tmp_path / "default.wav"
    p_seed0 = tmp_path / "seed0.wav"
    p_seed7 = tmp_path / "seed7.wav"
    buf.export(p_default, bit_depth=16)
    buf.export(p_seed0, bit_depth=16, dither_seed=0)
    buf.export(p_seed7, bit_depth=16, dither_seed=7)

    assert p_default.read_bytes() == p_seed0.read_bytes()
    assert p_default.read_bytes() != p_seed7.read_bytes()

    cfg = ExportConfig(format=ExportFormat.WAV, bit_depth=16, dither_seed=7)
    p_cfg = tmp_path / "cfg.wav"
    buf.export(p_cfg, config=cfg)
    assert p_cfg.read_bytes() == p_seed7.read_bytes()

    # Conflict detection still triggers when both config and dither_seed are supplied
    with pytest.raises(ValueError, match="config=ExportConfig"):
        buf.export(tmp_path / "conflict0.wav", config=cfg, dither_seed=0)
    with pytest.raises(ValueError, match="config=ExportConfig"):
        export_buffer(buf, tmp_path / "conflict1.wav", config=cfg, dither_seed=None)


# ---------------------------------------------------------------------------
# 2. AudioBuffer immutability & _from_trusted finiteness validation
# ---------------------------------------------------------------------------


def test_audio_buffer_sample_rate_and_data_are_immutable() -> None:
    buf = _sine_buffer(0.05)
    assert buf.sample_rate == SAMPLE_RATE

    with pytest.raises(AttributeError):
        buf.sample_rate = 44100  # type: ignore[misc]

    with pytest.raises(ValueError, match="read-only"):
        buf.data[0, 0] = np.nan

    # as_readonly() is an idempotent no-op
    assert buf.as_readonly() is buf
    assert buf.data.flags.writeable is False

    # to_frames_channels() caches read-only transposed array
    fc1 = buf.to_frames_channels()
    fc2 = buf.to_frames_channels()
    assert fc1 is fc2
    assert fc1.flags.writeable is False


def test_audio_buffer_from_trusted_rejects_nan_and_inf() -> None:
    nan_arr = np.zeros((2, 32), dtype=np.float32)
    nan_arr[0, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        AudioBuffer._from_trusted(nan_arr)

    inf_arr = np.zeros((2, 32), dtype=np.float32)
    inf_arr[1, 10] = -np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        AudioBuffer._from_trusted(inf_arr)

    ok = AudioBuffer._from_trusted(np.zeros((2, 32), dtype=np.float32))
    assert ok.sample_rate == SAMPLE_RATE
    with pytest.raises(ValueError, match="read-only"):
        ok.data[0, 0] = 1.0


# ---------------------------------------------------------------------------
# 3. Timeline 48 kHz validation
# ---------------------------------------------------------------------------


def test_timeline_rejects_non_48khz_sample_rate() -> None:
    tl_ok = Timeline(bpm=120.0, sample_rate=48000)
    assert tl_ok.sample_rate == SAMPLE_RATE

    with pytest.raises(ValidationError, match="48000"):
        Timeline(bpm=120.0, sample_rate=44100)


# ---------------------------------------------------------------------------
# 4. SMS synthesis 48 kHz boundary resampling
# ---------------------------------------------------------------------------


def test_sms_resynthesis_from_44100hz_resamples_to_48khz_exact_duration_and_pitch() -> (
    None
):
    src_sr = 44100
    duration_sec = 0.5
    n_src = round(duration_sec * src_sr)  # 22050 samples
    t = np.arange(n_src, dtype=np.float64) / src_sr
    freq_hz = 440.0
    mono = 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    stereo_44k = np.vstack([mono, 0.8 * mono]).astype(np.float32)

    expected_samples = round(duration_sec * SAMPLE_RATE)  # 24000 samples

    # 1. synthesize_sms
    model = analyze_sms(stereo_44k, sample_rate=src_sr)
    out_sms = synthesize_sms(model, seed=42, gl_iters=12)
    assert out_sms.sample_rate == SAMPLE_RATE
    assert out_sms.num_samples == expected_samples
    assert out_sms.duration_seconds == pytest.approx(duration_sec, abs=1e-4)

    # Verify pitch accuracy (dominant frequency stays near 440 Hz, not shifted to ~479 Hz)
    spec = np.abs(np.fft.rfft(out_sms.data[0].astype(np.float64)))
    freqs = np.fft.rfftfreq(out_sms.num_samples, 1.0 / SAMPLE_RATE)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - freq_hz) < 10.0

    # 2. synthesize_multires_sms
    mr_model = analyze_multires_sms(stereo_44k, sample_rate=src_sr)
    out_mr = synthesize_multires_sms(
        mr_model, seed=42, low_gl_iters=10, high_gl_iters=10
    )
    assert out_mr.sample_rate == SAMPLE_RATE
    assert out_mr.num_samples == expected_samples
    assert out_mr.duration_seconds == pytest.approx(duration_sec, abs=1e-4)

    # 3. synthesize_joint_stereo_sms
    js_model = analyze_joint_stereo_sms(stereo_44k, sample_rate=src_sr)
    out_js = synthesize_joint_stereo_sms(js_model, seed=42, gl_iters=12)
    assert out_js.sample_rate == SAMPLE_RATE
    assert out_js.num_samples == expected_samples
    assert out_js.duration_seconds == pytest.approx(duration_sec, abs=1e-4)
