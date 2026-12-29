"""Tests for WAV clip guards, TPDF dither, Session.render export options, and true-peak AAC export."""

from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl import SAMPLE_RATE, AudioBuffer, Session, measure_true_peak_dbtp


def _sine_buffer(
    seconds: float = 0.5,
    freq_hz: float = 1000.0,
    amplitude: float = 0.5,
    phase_rad: float = 0.0,
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)).astype(
        np.float32
    )
    return AudioBuffer(np.vstack([wave, wave]))


def _measure_thd_and_sfdr_db(
    signal: np.ndarray, freq_hz: float, sr: int = SAMPLE_RATE
) -> tuple[float, float]:
    """Compute harmonic distortion (THD, harmonics 2..10) and SFDR in dB on a coherent sine."""
    n = len(signal)
    spec = np.abs(np.fft.rfft(signal.astype(np.float64)))
    fund_bin = round(freq_hz * n / sr)
    fund_mag = float(spec[fund_bin])
    assert fund_mag > 0.0

    harm_power = 0.0
    for h in range(2, 11):
        h_bin = h * fund_bin
        if h_bin < len(spec):
            harm_power += float(spec[h_bin] ** 2)
    thd_db = float(10.0 * np.log10(max(harm_power, 1e-30) / (fund_mag**2)))

    mask = np.ones(len(spec), dtype=bool)
    mask[0] = False  # ignore DC
    lo = max(0, fund_bin - 2)
    hi = min(len(spec), fund_bin + 3)
    mask[lo:hi] = False
    max_spur = float(np.max(spec[mask]))
    sfdr_db = float(20.0 * np.log10(fund_mag / max(max_spur, 1e-30)))
    return thd_db, sfdr_db


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24"])
def test_save_wav_clip_guard_modes_on_hot_sine(tmp_path: Path, subtype: str) -> None:
    # +3.52 dBFS sine (amplitude = 1.5)
    amp = float(10.0 ** (3.52 / 20.0))
    buf = _sine_buffer(seconds=0.25, freq_hz=440.0, amplitude=amp)
    original = buf.data.copy()

    # warn (default)
    warn_path = tmp_path / f"warn_{subtype}.wav"
    with pytest.warns(UserWarning, match=r"\+3\.52 dBFS.*clipped samples"):
        buf.save_wav(warn_path, subtype=subtype)
    assert warn_path.exists()

    # raise
    raise_path = tmp_path / f"raise_{subtype}.wav"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        buf.save_wav(raise_path, subtype=subtype, clip_guard="raise")
    assert not raise_path.exists()

    # limit -> zero clipped samples and no warning
    limit_path = tmp_path / f"limit_{subtype}.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buf.save_wav(limit_path, subtype=subtype, clip_guard="limit", dither_seed=7)
    assert not caught
    loaded = AudioBuffer.load_wav(limit_path)
    assert float(np.max(np.abs(loaded.data))) < 1.0
    assert int(np.count_nonzero(np.abs(loaded.data) >= 1.0 - 1e-6)) == 0

    # none -> silent passthrough
    none_path = tmp_path / f"none_{subtype}.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buf.save_wav(none_path, subtype=subtype, clip_guard="none")
    assert not caught
    assert none_path.exists()

    # Source AudioBuffer must never be mutated
    assert np.array_equal(buf.data, original)


@pytest.mark.parametrize("subtype", ["FLOAT", "DOUBLE"])
def test_save_wav_float_subtypes_bypass_clip_guard(
    tmp_path: Path, subtype: str
) -> None:
    amp = float(10.0 ** (3.52 / 20.0))
    buf = _sine_buffer(seconds=0.25, freq_hz=440.0, amplitude=amp)
    out_path = tmp_path / f"hot_{subtype}.wav"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buf.save_wav(out_path, subtype=subtype, clip_guard="raise")
    assert not caught

    info = sf.info(str(out_path))
    assert info.subtype == subtype
    loaded = AudioBuffer.load_wav(out_path)
    assert np.allclose(loaded.data, buf.data, atol=1e-6)
    assert float(np.max(np.abs(loaded.data))) == pytest.approx(amp, rel=1e-3)


def test_save_wav_pcm16_tpdf_dither_improves_thd_and_sfdr(tmp_path: Path) -> None:
    # -90 dBFS 1 kHz sine over 1.0 s (exact FFT bin 1000 at 48 kHz)
    amp = float(10.0 ** (-90.0 / 20.0))
    buf = _sine_buffer(seconds=1.0, freq_hz=1000.0, amplitude=amp)
    original = buf.data.copy()

    undithered_path = tmp_path / "undithered.wav"
    buf.save_wav(undithered_path, subtype="PCM_16", dither="none")
    undithered = AudioBuffer.load_wav(undithered_path)
    thd_raw, _ = _measure_thd_and_sfdr_db(undithered.data[0], freq_hz=1000.0)
    assert thd_raw > -15.0  # severe odd-harmonic distortion (~ -7.66 dB)

    dithered_path = tmp_path / "dithered.wav"
    buf.save_wav(dithered_path, subtype="PCM_16", dither_seed=42)
    dithered = AudioBuffer.load_wav(dithered_path)
    thd_dithered, sfdr_dithered = _measure_thd_and_sfdr_db(
        dithered.data[0], freq_hz=1000.0
    )
    assert thd_dithered <= -30.0
    assert sfdr_dithered > 35.0

    # Determinism with explicit seed
    dithered_path_2 = tmp_path / "dithered_repeat.wav"
    buf.save_wav(dithered_path_2, subtype="PCM_16", dither_seed=42)
    assert dithered_path.read_bytes() == dithered_path_2.read_bytes()

    # Source AudioBuffer must not be mutated
    assert np.array_equal(buf.data, original)


def _strip_wav_peak_timestamp(raw: bytes) -> bytes:
    """Zero the 4-byte Unix epoch timestamp inside a WAV PEAK chunk (if present)."""
    idx = raw.find(b"PEAK")
    if idx < 0 or idx + 16 > len(raw):
        return raw
    # RIFF PEAK chunk layout: b"PEAK" (4) + size (4) + version (4) + timestamp (4)
    buf = bytearray(raw)
    buf[idx + 12 : idx + 16] = b"\x00\x00\x00\x00"
    return bytes(buf)


def test_save_wav_dither_auto_skips_pcm24_and_float(tmp_path: Path) -> None:
    buf = _sine_buffer(seconds=0.1, freq_hz=1000.0, amplitude=0.25)

    p24_auto = tmp_path / "p24_auto.wav"
    p24_none = tmp_path / "p24_none.wav"
    buf.save_wav(p24_auto, subtype="PCM_24", dither="auto", dither_seed=1)
    buf.save_wav(p24_none, subtype="PCM_24", dither="none")
    assert p24_auto.read_bytes() == p24_none.read_bytes()

    flt_tpdf = tmp_path / "flt_tpdf.wav"
    flt_none = tmp_path / "flt_none.wav"
    buf.save_wav(flt_tpdf, subtype="FLOAT", dither="tpdf", dither_seed=1)
    buf.save_wav(flt_none, subtype="FLOAT", dither="none")
    assert _strip_wav_peak_timestamp(
        flt_tpdf.read_bytes()
    ) == _strip_wav_peak_timestamp(flt_none.read_bytes())
    assert np.array_equal(
        AudioBuffer.load_wav(flt_tpdf).data, AudioBuffer.load_wav(flt_none).data
    )


def test_save_wav_and_session_render_validate_options(tmp_path: Path) -> None:
    buf = _sine_buffer(seconds=0.1)
    with pytest.raises(ValueError, match="clip_guard"):
        buf.save_wav(tmp_path / "bad.wav", clip_guard="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dither"):
        buf.save_wav(tmp_path / "bad.wav", dither="invalid")  # type: ignore[arg-type]

    session = Session(bpm=120.0, bars=1.0, title="invalid_opts")
    session.add_track("tone", buf)
    with pytest.raises(ValueError, match="clip_guard"):
        session.render(tmp_path / "out", clip_guard="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dither"):
        session.render(tmp_path / "out", dither="invalid")  # type: ignore[arg-type]


def test_session_render_float_stem_subtype_and_forwarding(tmp_path: Path) -> None:
    # +2.92 dBFS unmastered stem
    amp = float(10.0 ** (2.92 / 20.0))
    hot = _sine_buffer(seconds=2.0, freq_hz=220.0, amplitude=amp)

    session = Session(bpm=120.0, bars=1.0, title="hot_stem_test")
    session.add_bus("synth_bus")
    session.add_track("hot_lead", hot, bus="synth_bus")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = session.render(
            tmp_path / "float_stems",
            target_lufs=-14.0,
            save_bus_stems=True,
            stem_subtype="FLOAT",
            mix_subtype="PCM_16",
            dither="auto",
            clip_guard="raise",
        )
    assert not caught

    stem_path = bundle.stems_dir / "hot_lead.wav"
    assert sf.info(str(stem_path)).subtype == "FLOAT"
    loaded_stem = AudioBuffer.load_wav(stem_path)
    assert float(np.max(np.abs(loaded_stem.data))) == pytest.approx(amp, rel=1e-3)

    assert bundle.bus_stems_dir is not None
    bus_path = bundle.bus_stems_dir / "synth_bus.wav"
    assert sf.info(str(bus_path)).subtype == "FLOAT"
    assert sf.info(str(bundle.mix_path)).subtype == "PCM_16"

    # Integer stems with clip_guard="limit" avoid warnings and write zero clipped samples
    with warnings.catch_warnings(record=True) as caught_limit:
        warnings.simplefilter("always")
        limited = session.render(
            tmp_path / "limited_stems",
            target_lufs=-14.0,
            stem_subtype="PCM_24",
            clip_guard="limit",
        )
    assert not caught_limit
    limited_stem = AudioBuffer.load_wav(limited.stems_dir / "hot_lead.wav")
    assert float(np.max(np.abs(limited_stem.data))) < 1.0


def test_save_m4a_true_peak_trim_and_bitrate_adaptive_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[list[str], bytes]] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured.append((list(cmd), input))
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)

    # 12 kHz tone at 48 kHz with pi/4 phase has true peak +3.01 dB above sample peak.
    # Taper edges so reflection padding sees zero discontinuity, yielding exact +0.79 dBTP.
    amp_hot_tp = float(10.0 ** (0.79 / 20.0))
    tone_arr = _sine_buffer(
        seconds=0.25, freq_hz=12000.0, amplitude=amp_hot_tp, phase_rad=np.pi / 4.0
    ).data.copy()
    fade = np.hanning(512).astype(np.float32)
    tone_arr[:, :256] *= fade[:256]
    tone_arr[:, -256:] *= fade[256:]
    tone = AudioBuffer(tone_arr)
    assert measure_true_peak_dbtp(tone) == pytest.approx(0.79, abs=0.05)

    out_320 = tmp_path / "tone_320k.m4a"
    with pytest.warns(UserWarning, match=r"save_m4a trimmed true peak"):
        tone.save_m4a(out_320, bitrate="320k", max_peak_dbfs=-2.8)
    cmd_320, pcm_320 = captured[-1]
    assert "-cutoff" not in cmd_320
    assert "-aac_pns" in cmd_320

    piped_frames = np.frombuffer(pcm_320, dtype="<f4").reshape(-1, 2)
    piped_buf = AudioBuffer.from_frames_channels(piped_frames)
    assert measure_true_peak_dbtp(piped_buf) <= -2.8

    # Inter-sample peak > -2.8 dBTP even when sample peak < -2.8 dBFS
    amp_isp = float(10.0 ** (-2.9 / 20.0) / np.sin(np.pi / 4.0))
    isp_tone = _sine_buffer(
        seconds=0.25, freq_hz=12000.0, amplitude=amp_isp, phase_rad=np.pi / 4.0
    )
    assert isp_tone.peak_dbfs() < -2.8
    assert measure_true_peak_dbtp(isp_tone) > -2.8
    with pytest.warns(UserWarning, match=r"save_m4a trimmed true peak"):
        isp_tone.save_m4a(tmp_path / "isp.m4a", bitrate="256k", max_peak_dbfs=-2.8)
    cmd_256, pcm_256 = captured[-1]
    assert "-cutoff" not in cmd_256
    isp_piped = AudioBuffer.from_frames_channels(
        np.frombuffer(pcm_256, dtype="<f4").reshape(-1, 2)
    )
    assert measure_true_peak_dbtp(isp_piped) <= -2.8

    # Bitrates below 256k apply adaptive cutoff
    tone.save_m4a(tmp_path / "tone_192k.m4a", bitrate="192k")
    cmd_192, _ = captured[-1]
    idx_192 = cmd_192.index("-cutoff")
    assert cmd_192[idx_192 + 1] == "18000"

    tone.save_m4a(tmp_path / "tone_128k.m4a", bitrate="128k")
    cmd_128, _ = captured[-1]
    idx_128 = cmd_128.index("-cutoff")
    assert cmd_128[idx_128 + 1] == "16000"

    # Explicit cutoff_hz override
    tone.save_m4a(tmp_path / "tone_override.m4a", bitrate="320k", cutoff_hz=15000)
    cmd_ovr, _ = captured[-1]
    idx_ovr = cmd_ovr.index("-cutoff")
    assert cmd_ovr[idx_ovr + 1] == "15000"

    # Invalid cutoff_hz raises ValueError
    with pytest.raises(ValueError, match="cutoff_hz"):
        tone.save_m4a(tmp_path / "bad_cutoff.m4a", cutoff_hz=0)
    with pytest.raises(ValueError, match="cutoff_hz"):
        tone.save_m4a(tmp_path / "bad_cutoff_neg.m4a", cutoff_hz=-1000)


def _isp_buffer(seconds: float = 0.25, sample_amp: float = 0.85) -> AudioBuffer:
    """Build a 48 kHz buffer with ~-1.41 dBFS sample peak and ~+2.23 dBTP true peak."""
    n = round(seconds * SAMPLE_RATE)
    p_low = np.tile(np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32), 3)
    p_hi = np.tile(np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0], dtype=np.float32), 2)
    pattern = 0.54 * p_low + 0.46 * p_hi
    pattern = (pattern / np.max(np.abs(pattern))) * np.float32(sample_amp)
    wave = np.tile(pattern, (n // len(pattern)) + 1)[:n].copy()
    fade = np.hanning(512).astype(np.float32)
    wave[:256] *= fade[:256]
    wave[-256:] *= fade[256:]
    return AudioBuffer(np.vstack([wave, wave]))


@pytest.mark.parametrize("ext", [".wav", ".flac", ".aiff", ".mp3", ".ogg", ".m4a"])
def test_export_buffer_clip_guard_across_all_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
) -> None:
    from vibewhl.core.export import export_buffer

    captured_pcm: list[bytes] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured_pcm.append(input)
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    if ext == ".m4a":
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
        )
        monkeypatch.setattr(subprocess, "run", _fake_run)

    amp = float(10.0 ** (3.52 / 20.0))
    buf = _sine_buffer(seconds=0.25, freq_hz=440.0, amplitude=amp)

    # warn (default)
    warn_path = tmp_path / f"warn{ext}"
    with pytest.warns(UserWarning, match=r"\+3\.52 dBFS.*clipped samples"):
        export_buffer(buf, warn_path)
    assert warn_path.exists()

    # raise -> ValueError and no output file created
    raise_path = tmp_path / f"raise{ext}"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        export_buffer(buf, raise_path, clip_guard="raise")
    assert not raise_path.exists()

    # limit -> zero warnings and peak < 0 dBFS with 0 clipped samples
    limit_path = tmp_path / f"limit{ext}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_buffer(buf, limit_path, clip_guard="limit", dither_seed=7)
    assert not caught
    assert limit_path.exists()
    if ext == ".m4a":
        decoded = np.frombuffer(captured_pcm[-1], dtype="<f4").reshape(-1, 2)
    else:
        decoded, _ = sf.read(str(limit_path), dtype="float32")
    assert float(np.max(np.abs(decoded))) < 1.0
    assert int(np.count_nonzero(np.abs(decoded) >= 1.0)) == 0

    # none -> silent passthrough
    none_path = tmp_path / f"none{ext}"
    with warnings.catch_warnings(record=True) as caught_none:
        warnings.simplefilter("always")
        export_buffer(buf, none_path, clip_guard="none")
    assert not caught_none
    assert none_path.exists()


@pytest.mark.parametrize("bit_depth", ["FLOAT", "DOUBLE"])
def test_export_buffer_float_subtypes_bypass_clip_guard(
    tmp_path: Path, bit_depth: str
) -> None:
    from vibewhl.core.export import export_buffer

    amp = float(10.0 ** (3.52 / 20.0))
    buf = _sine_buffer(seconds=0.2, freq_hz=440.0, amplitude=amp)
    out = tmp_path / f"hot_{bit_depth}.wav"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_buffer(buf, out, bit_depth=bit_depth, clip_guard="raise", dither="tpdf")
    assert not caught
    assert sf.info(str(out)).subtype == bit_depth
    loaded = AudioBuffer.load_wav(out)
    assert float(np.max(np.abs(loaded.data))) == pytest.approx(amp, rel=1e-3)


def test_export_buffer_resampling_reflect_padding_and_post_resample_clip_guard(
    tmp_path: Path,
) -> None:
    from vibewhl.core.export import export_buffer

    # 1. 0.95 constant DC resampled 48 kHz -> 44.1 kHz has zero edge ringing above 0.9501
    dc = AudioBuffer(np.full((2, SAMPLE_RATE // 2), 0.95, dtype=np.float32))
    dc_out = tmp_path / "dc_44100.wav"
    export_buffer(dc, dc_out, sample_rate=44100, bit_depth=24, dither="none")
    dc_data, sr = sf.read(str(dc_out), dtype="float64")
    assert sr == 44100
    assert float(np.max(np.abs(dc_data))) <= 0.9501
    assert float(np.min(dc_data)) >= 0.9499

    # 2. -1.41 dBFS sample peak / +2.23 dBTP true peak triggers clip_guard after 44.1 kHz resample
    isp = _isp_buffer(seconds=0.25, sample_amp=0.85)
    assert isp.peak_dbfs() == pytest.approx(-1.41, abs=0.05)
    assert measure_true_peak_dbtp(isp) == pytest.approx(2.23, abs=0.1)

    with pytest.warns(UserWarning, match=r"clipped samples"):
        export_buffer(
            isp, tmp_path / "isp_warn.wav", sample_rate=44100, clip_guard="warn"
        )

    with pytest.raises(ValueError, match=r"clipped samples"):
        export_buffer(
            isp, tmp_path / "isp_raise.wav", sample_rate=44100, clip_guard="raise"
        )
    assert not (tmp_path / "isp_raise.wav").exists()

    limited_path = tmp_path / "isp_limit.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_buffer(isp, limited_path, sample_rate=44100, clip_guard="limit")
    assert not caught
    lim_data, _ = sf.read(str(limited_path), dtype="float32")
    assert float(np.max(np.abs(lim_data))) < 1.0
    assert int(np.count_nonzero(np.abs(lim_data) >= 1.0)) == 0


def test_24bit_dither_zero_lsb_quantization_error(tmp_path: Path) -> None:
    from vibewhl.core.dither import apply_dither
    from vibewhl.core.export import apply_tpdf_dither, export_buffer

    buf = _sine_buffer(seconds=0.2, freq_hz=440.0, amplitude=0.75)

    # apply_tpdf_dither preserves float64 and round-trips through soundfile PCM_24 with 0 LSB error
    dithered = apply_tpdf_dither(buf.to_frames_channels(), bit_depth=24, seed=42)
    assert dithered.dtype == np.float64
    p_direct = tmp_path / "direct_24.wav"
    sf.write(str(p_direct), dithered, SAMPLE_RATE, subtype="PCM_24")
    read_direct, _ = sf.read(str(p_direct), dtype="float64")
    assert float(np.max(np.abs(dithered - read_direct)) * (1 << 23)) == 0.0

    # export_buffer with 24-bit TPDF and noise_shaped dither achieves 0 LSB error vs apply_dither
    for mode in ("tpdf", "noise_shaped"):
        out = tmp_path / f"export_24_{mode}.wav"
        export_buffer(buf, out, bit_depth=24, dither=mode, dither_seed=42)
        expected = apply_dither(
            buf.to_frames_channels(), bit_depth=24, mode=mode, seed=42, sample_axis=0
        )
        read_back, _ = sf.read(str(out), dtype="float64")
        assert float(np.max(np.abs(expected - read_back)) * (1 << 23)) == 0.0


def test_session_render_multi_export_preserves_fidelity_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from vibewhl.core.export import ExportConfig, ExportFormat, read_audio_metadata

    # Hot stem (+3.52 dBFS) to verify stem_subtype="FLOAT" and clip_guard enforcement
    amp = float(10.0 ** (3.52 / 20.0))
    hot = _sine_buffer(seconds=1.0, freq_hz=440.0, amplitude=amp)

    session = Session(bpm=120.0, bars=0.5, title="Studio Master")
    session.add_bus("lead_bus")
    session.add_track("hot_lead", hot, bus="lead_bus")

    # 1. metadata + mix_subtype="PCM_16" + stem_subtype="FLOAT" + clip_guard="limit" + dither="noise_shaped"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = session.render(
            tmp_path / "meta_render",
            bypass_mastering=True,
            save_bus_stems=True,
            metadata={"title": "Tagged Master", "artist": "Engineer"},
            mix_subtype="PCM_16",
            stem_subtype="FLOAT",
            clip_guard="limit",
            dither="noise_shaped",
            dither_seed=42,
        )
    assert not caught
    assert sf.info(str(bundle.mix_path)).subtype == "PCM_16"
    assert sf.info(str(bundle.stems_dir / "hot_lead.wav")).subtype == "FLOAT"
    assert bundle.bus_stems_dir is not None
    assert sf.info(str(bundle.bus_stems_dir / "lead_bus.wav")).subtype == "FLOAT"

    tags = read_audio_metadata(bundle.mix_path)
    assert tags.get("title") == "Tagged Master"
    assert tags.get("artist") == "Engineer"

    mix_data, _ = sf.read(str(bundle.mix_path), dtype="float64")
    assert float(np.max(np.abs(mix_data))) < 1.0
    assert int(np.count_nonzero(np.abs(mix_data) >= 1.0)) == 0

    # Verify mix matches direct save_wav with noise_shaped dither and clip_guard="limit"
    ref_mix = tmp_path / "ref_mix.wav"
    bundle.mix.save_wav(
        ref_mix,
        subtype="PCM_16",
        clip_guard="limit",
        dither="noise_shaped",
        dither_seed=42,
    )
    ref_data, _ = sf.read(str(ref_mix), dtype="float64")
    assert np.array_equal(mix_data, ref_data)

    # 2. clip_guard="raise" raises ValueError on hot buffers even when exports is provided
    with pytest.raises(ValueError, match=r"clipped samples"):
        session.render(
            tmp_path / "exports_raise",
            bypass_mastering=True,
            exports=[ExportConfig(format=ExportFormat.WAV)],
            clip_guard="raise",
        )

    # 3. M4A codec & max_peak_dbfs forwarded in multi-export mode + report m4a_trim_db parity
    captured_cmds: list[tuple[list[str], bytes]] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured_cmds.append((list(cmd), input))
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)

    isp = _isp_buffer(seconds=1.0, sample_amp=0.85)
    isp_sess = Session(bpm=120.0, bars=0.5, title="ISP M4A")
    isp_sess.add_track("isp", isp)
    with pytest.warns(UserWarning, match=r"save_m4a trimmed true peak"):
        m4a_bundle = isp_sess.render(
            tmp_path / "m4a_meta",
            bypass_mastering=True,
            export_m4a=True,
            m4a_codec="aac_at",
            m4a_max_peak_dbfs=-1.0,
            metadata={"title": "ISP Master"},
            write_report=True,
        )
    assert m4a_bundle.mix_m4a_path is not None and m4a_bundle.mix_m4a_path.exists()
    cmd, pcm = captured_cmds[-1]
    assert cmd[cmd.index("-c:a") + 1] == "aac_at"
    piped = AudioBuffer.from_frames_channels(
        np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    )
    assert measure_true_peak_dbtp(piped) <= -1.0 + 1e-3

    assert m4a_bundle.report is not None and m4a_bundle.report_path is not None
    report_json = json.loads(m4a_bundle.report_path.read_text(encoding="utf-8"))
    assert report_json["m4a_trim_db"] == pytest.approx(
        m4a_bundle.report.m4a_trim_db, abs=1e-6
    )
    assert report_json["m4a_trim_db"] < -3.0


def test_compute_m4a_peak_trim_db_matches_encode_m4a_frames_true_peak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl.core.buffer import _encode_m4a_frames, compute_m4a_peak_trim_db

    captured_pcm: list[bytes] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured_pcm.append(input)
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)

    isp = _isp_buffer(seconds=0.25, sample_amp=0.85)
    assert isp.peak_dbfs() == pytest.approx(-1.41, abs=0.05)
    assert measure_true_peak_dbtp(isp) == pytest.approx(2.23, abs=0.1)

    reported_trim = compute_m4a_peak_trim_db(isp, -1.0)
    assert reported_trim == pytest.approx(-3.227, abs=0.1)

    _encode_m4a_frames(
        isp.to_frames_channels(),
        tmp_path / "isp.m4a",
        sample_rate=isp.sample_rate,
        max_peak_dbfs=-1.0,
        warn_on_trim=False,
    )
    piped = np.frombuffer(captured_pcm[-1], dtype="<f4").reshape(-1, 2)
    actual_trim_db = float(
        20.0 * np.log10(float(np.max(np.abs(piped))) / float(np.max(np.abs(isp.data))))
    )
    assert reported_trim == pytest.approx(actual_trim_db, abs=0.01)


def test_resampled_wav_cues_batch_immutability_and_session_cue_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 9: Resampled WAV cue/loop/BWF scaling, batch metadata immutability, and Session .cue sidecar publish/rollback."""
    import os

    from vibewhl.assembly import Session
    from vibewhl.core._wav_chunks import (
        BwfMetadata,
        CueMarker,
        SamplerLoop,
        read_wav_riff_chunks,
    )
    from vibewhl.core.export import (
        ExportConfig,
        ExportMetadata,
        export_buffer,
        export_buffer_batch,
    )

    # 1. 48 kHz -> 44.1 kHz rescaling of CueMarker, SamplerLoop, BwfMetadata, and .cue sidecar
    buf = AudioBuffer(np.zeros((2, 48000 * 2), dtype=np.float32))
    meta = ExportMetadata(
        title="ResampleTest",
        cue_markers=(
            CueMarker(position_samples=24000, label="Half"),
            CueMarker(position_samples=48000, label="One"),
        ),
        sampler_loop=SamplerLoop(start_sample=24000, end_sample=48000),
        bwf=BwfMetadata(time_reference=48000),
    )
    wav_441 = tmp_path / "resampled.wav"
    res = export_buffer(
        buf,
        wav_441,
        sample_rate=44100,
        metadata=meta,
        write_cue_sheet=True,
    )
    assert res.sidecar_paths == (wav_441.with_suffix(".cue"),)
    assert wav_441.with_suffix(".cue").exists()

    chunks = read_wav_riff_chunks(wav_441)
    assert [c["position_samples"] for c in chunks["cue_markers"]] == [22050, 44100]
    assert chunks["smpl"]["loops"][0]["start_sample"] == 22050
    assert chunks["smpl"]["loops"][0]["end_sample"] == 44100
    assert chunks["bext"]["time_reference"] == 44100
    cue_text = wav_441.with_suffix(".cue").read_text(encoding="utf-8")
    assert "INDEX 01 00:01:00" in cue_text

    # 2. export_buffer_batch multi-rate does not mutate shared ExportMetadata
    batch_items = [
        (
            tmp_path / "b48.wav",
            ExportConfig(
                format="wav", sample_rate=48000, metadata=meta, write_cue_sheet=True
            ),
        ),
        (
            tmp_path / "b441.wav",
            ExportConfig(
                format="wav", sample_rate=44100, metadata=meta, write_cue_sheet=True
            ),
        ),
    ]
    batch_results = export_buffer_batch(buf, batch_items)
    assert len(batch_results) == 2
    assert [c.position_samples for c in meta.cue_markers] == [24000, 48000]
    assert (
        read_wav_riff_chunks(tmp_path / "b48.wav")["cue_markers"][0]["position_samples"]
        == 24000
    )
    assert (
        read_wav_riff_chunks(tmp_path / "b441.wav")["cue_markers"][0][
            "position_samples"
        ]
        == 22050
    )

    # 3. Session.render() at 44.1 kHz with write_cue_sheet=True publishes mix.cue with scaled Chorus cue at 88200
    sess = Session(bpm=120.0, bars=2.0, title="CueSession")
    sess.playlist.markers.add(4.0, "Chorus")
    sess.add_track("Tone", AudioBuffer(np.full((2, 48000 * 4), 0.1, dtype=np.float32)))
    out_dir = tmp_path / "render_out"
    export_cfg = ExportConfig(format="wav", sample_rate=44100, write_cue_sheet=True)
    sess.render(out_dir, exports=[export_cfg])
    mix_wav = out_dir / "mix.wav"
    mix_cue = out_dir / "mix.cue"
    assert mix_wav.exists()
    assert mix_cue.exists()
    mix_chunks = read_wav_riff_chunks(mix_wav)
    chorus_cues = [c for c in mix_chunks["cue_markers"] if c["label"] == "Chorus"]
    assert len(chorus_cues) == 1
    assert chorus_cues[0]["position_samples"] == 88200

    # 4. Rollback test: failure during atomic publish restores prior .cue
    mix_cue.write_text("ORIGINAL_CUE_CONTENT", encoding="utf-8")
    real_replace = os.replace
    calls = {"count": 0}

    def _fail_second_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("Simulated publish failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(OSError, match="Simulated publish failure"):
        sess.render(out_dir, exports=[export_cfg])
    assert mix_cue.read_text(encoding="utf-8") == "ORIGINAL_CUE_CONTENT"
