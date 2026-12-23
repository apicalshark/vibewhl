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
    assert flt_tpdf.read_bytes() == flt_none.read_bytes()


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
        Path(cmd[-1]).write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)

    # 12 kHz tone at 48 kHz with pi/4 phase has true peak +3.01 dB above sample peak.
    # Taper edges so reflection padding sees zero discontinuity, yielding exact +0.79 dBTP.
    amp_hot_tp = float(10.0 ** (0.79 / 20.0))
    tone = _sine_buffer(
        seconds=0.25, freq_hz=12000.0, amplitude=amp_hot_tp, phase_rad=np.pi / 4.0
    )
    fade = np.hanning(512).astype(np.float32)
    tone.data[:, :256] *= fade[:256]
    tone.data[:, -256:] *= fade[256:]
    assert measure_true_peak_dbtp(tone) == pytest.approx(0.79, abs=0.05)

    out_320 = tmp_path / "tone_320k.m4a"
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
