"""Tests for audio restoration DSP stages, FXChain integration, catalog, and studio presets."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import effect_catalog
from vibewhl.core.presets import build_fx_chain_from_preset, preset_from_fx_chain
from vibewhl.fx import (
    ALLOWED_PRESET_STAGES,
    CHANNEL_CHAIN_PRESETS,
    FX_STAGE_REGISTRY,
    FXChain,
    de_click,
    de_hum,
    de_plosive,
    de_reverb,
    get_channel_chain,
    spectral_denoise,
)

RESTORATION_STAGES = (
    "spectral_denoise",
    "de_hum",
    "de_click",
    "de_reverb",
    "de_plosive",
)


def _sine_buf(
    freq_hz: float, duration_sec: float = 0.5, amp: float = 0.35
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _noise_buf(
    duration_sec: float = 0.5, amp: float = 0.08, seed: int = 12345
) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(duration_sec * SAMPLE_RATE)
    data = rng.normal(0.0, amp, size=(2, n)).astype(np.float32)
    return AudioBuffer(data)


def _tone_power_db(buf: AudioBuffer, freq_hz: float, bw_hz: float = 12.0) -> float:
    x = buf.data[0].astype(np.float64)
    trim = min(x.size // 8, 4096)
    if x.size > 2 * trim + 2048:
        x = x[trim:-trim]
    win = np.hanning(x.size)
    n_fft = 1 << int(np.ceil(np.log2(max(8192, x.size))))
    spec = np.abs(np.fft.rfft(x * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    mask = np.abs(freqs - freq_hz) <= bw_hz
    return float(10.0 * np.log10(max(float(np.sum(spec[mask])), 1e-18)))


def _band_rms(buf: AudioBuffer, lo_hz: float, hi_hz: float) -> float:
    sos = signal.butter(
        4, [lo_hz, hi_hz], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    filt = signal.sosfilt(sos, buf.data.astype(np.float64), axis=1)
    return float(np.sqrt(np.mean(filt**2)))


# ---------------------------------------------------------------------------
# 1. Canonical contract, edge cases, exact dry bypass, determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (spectral_denoise, {}),
        (de_hum, {}),
        (de_click, {}),
        (de_reverb, {}),
        (de_plosive, {}),
    ],
)
def test_restoration_edge_cases_bypass_and_determinism(
    fn, kwargs: dict[str, object]
) -> None:
    # 1. Empty buffer
    empty = AudioBuffer.silence(0)
    out_empty = fn(empty, **kwargs)
    assert out_empty.shape == (2, 0)
    assert out_empty.data.dtype == np.float32
    assert out_empty.sample_rate == SAMPLE_RATE

    # 2. Silence buffer
    silence = AudioBuffer.silence(SAMPLE_RATE // 4)
    out_sil = fn(silence, **kwargs)
    assert out_sil.shape == silence.shape
    assert np.all(out_sil.data == 0.0)
    assert np.all(np.isfinite(out_sil.data))

    # 3. Very short buffer (shorter than one FFT window)
    short = _sine_buf(440.0, duration_sec=0.005)  # 240 samples < 2048
    out_short = fn(short, **kwargs)
    assert out_short.shape == short.shape
    assert out_short.data.dtype == np.float32
    assert np.all(np.isfinite(out_short.data))

    # 4. Exact dry bypass at mix=0.0
    tone = _sine_buf(440.0, duration_sec=0.25)
    bypassed = fn(tone, **kwargs, mix=0.0)
    assert np.array_equal(bypassed.data, tone.data)

    # 5. Deterministic bit-reproducible output
    run1 = fn(tone, **kwargs)
    run2 = fn(tone, **kwargs)
    assert np.array_equal(run1.data, run2.data)
    assert np.all(np.isfinite(run1.data))


# ---------------------------------------------------------------------------
# 2. Measurable artifact reduction on synthetic signals
# ---------------------------------------------------------------------------


def test_spectral_denoise_reduces_broadband_noise_with_profile_and_auto() -> None:
    # Signal: 0.3s noise-only intro + 0.5s 440 Hz tone + noise + 0.2s noise-only outro
    n_intro = round(0.3 * SAMPLE_RATE)
    n_mid = round(0.5 * SAMPLE_RATE)
    n_outro = round(0.2 * SAMPLE_RATE)
    n_tot = n_intro + n_mid + n_outro

    rng = np.random.default_rng(77)
    noise = rng.normal(0.0, 0.06, size=(2, n_tot)).astype(np.float32)
    t_mid = np.arange(n_mid, dtype=np.float64) / SAMPLE_RATE
    tone_mid = (0.35 * np.sin(2.0 * np.pi * 440.0 * t_mid)).astype(np.float32)

    mixed = noise.copy()
    mixed[:, n_intro : n_intro + n_mid] += tone_mid[np.newaxis, :]
    buf = AudioBuffer(mixed)
    profile = AudioBuffer(noise[:, :n_intro].copy())

    # Explicit noise profile mode
    cleaned_prof = spectral_denoise(
        buf, noise_profile=profile, reduction_db=16.0, floor_db=-24.0, smoothing=0.6
    )
    assert np.all(np.isfinite(cleaned_prof.data))
    in_noise_rms = float(np.sqrt(np.mean(buf.data[:, 2048 : n_intro - 2048] ** 2)))
    out_noise_rms = float(
        np.sqrt(np.mean(cleaned_prof.data[:, 2048 : n_intro - 2048] ** 2))
    )
    noise_drop_db = 20.0 * np.log10((in_noise_rms + 1e-12) / (out_noise_rms + 1e-12))
    assert noise_drop_db >= 8.0, (
        f"Expected >= 8 dB noise reduction, got {noise_drop_db:.2f} dB"
    )

    # Tone integrity preserved
    in_tone_db = _tone_power_db(
        AudioBuffer(buf.data[:, n_intro : n_intro + n_mid]), 440.0
    )
    out_tone_db = _tone_power_db(
        AudioBuffer(cleaned_prof.data[:, n_intro : n_intro + n_mid]), 440.0
    )
    assert abs(out_tone_db - in_tone_db) < 2.0

    # Automatic quiet-frame estimation mode (noise_profile=None)
    cleaned_auto = spectral_denoise(
        buf, reduction_db=16.0, floor_db=-24.0, smoothing=0.6
    )
    auto_noise_rms = float(
        np.sqrt(np.mean(cleaned_auto.data[:, 2048 : n_intro - 2048] ** 2))
    )
    auto_drop_db = 20.0 * np.log10((in_noise_rms + 1e-12) / (auto_noise_rms + 1e-12))
    assert auto_drop_db >= 6.0, (
        f"Expected >= 6 dB auto noise reduction, got {auto_drop_db:.2f} dB"
    )


@pytest.mark.parametrize("base_hz", [50.0, 60.0])
def test_de_hum_attenuates_fundamental_and_harmonics_preserving_signal(
    base_hz: float,
) -> None:
    dur = 1.0
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Desired vocal-range tone at 440 Hz + mains hum (1st, 2nd, 3rd harmonics)
    sig = (
        0.30 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * base_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * (2.0 * base_hz) * t)
        + 0.10 * np.sin(2.0 * np.pi * (3.0 * base_hz) * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))

    out = de_hum(buf, base_hz=base_hz, harmonics=4, q=35.0, depth_db=24.0)
    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))

    for k in (1, 2, 3):
        fk = base_hz * k
        drop_db = _tone_power_db(buf, fk, bw_hz=5.0) - _tone_power_db(
            out, fk, bw_hz=5.0
        )
        assert drop_db >= 14.0, (
            f"Expected >= 14 dB cut at {fk} Hz, got {drop_db:.2f} dB"
        )

    # Desired 440 Hz tone must be preserved
    tone_delta = abs(_tone_power_db(out, 440.0) - _tone_power_db(buf, 440.0))
    assert tone_delta < 0.5, f"440 Hz tone shifted by {tone_delta:.2f} dB"


def test_de_click_heals_impulse_spikes_without_altering_clean_signal() -> None:
    clean = _sine_buf(440.0, duration_sec=0.5, amp=0.30)
    # Clean signal should remain virtually untouched
    clean_out = de_click(clean, sensitivity=0.6, max_click_ms=2.0)
    assert np.allclose(clean_out.data, clean.data, atol=1e-5)

    # Inject sharp digital clicks (1-sample and 3-sample impulses)
    clicked_data = clean.data.copy()
    click_indices = [6000, 12000, 18000]
    for idx in click_indices:
        clicked_data[:, idx] += 0.85
    clicked_data[:, 12001] -= 0.70
    clicked = AudioBuffer(clicked_data)

    repaired = de_click(clicked, sensitivity=0.6, max_click_ms=2.0)
    assert repaired.shape == clicked.shape
    assert np.all(np.isfinite(repaired.data))

    # Measure peak error against clean reference around clicks
    err_before = float(np.max(np.abs(clicked.data - clean.data)))
    err_after = float(np.max(np.abs(repaired.data - clean.data)))
    assert err_before > 0.7
    assert err_after < err_before * 0.15, (
        f"Expected >85% click peak reduction (before={err_before:.4f}, after={err_after:.4f})"
    )


def test_de_reverb_attenuates_decay_tail_while_preserving_direct_onset() -> None:
    dur = 1.2
    n = round(dur * SAMPLE_RATE)

    # Direct onset burst (0.05s..0.10s) followed by exponential diffuse reverb tail
    rng = np.random.default_rng(2026)
    onset_start = round(0.05 * SAMPLE_RATE)
    onset_len = round(0.04 * SAMPLE_RATE)
    tail_len = n - (onset_start + onset_len)

    dry_burst = np.zeros(n, dtype=np.float64)
    tb = np.arange(onset_len, dtype=np.float64) / SAMPLE_RATE
    dry_burst[onset_start : onset_start + onset_len] = (
        0.55 * np.hanning(onset_len) * np.sin(2.0 * np.pi * 660.0 * tb)
    )

    tt = np.arange(tail_len, dtype=np.float64) / SAMPLE_RATE
    tail_env = 0.25 * np.exp(-tt / 0.28)
    tail_sig = tail_env * (
        0.6 * np.sin(2.0 * np.pi * 660.0 * tt)
        + 0.4 * rng.normal(0.0, 0.5, size=tail_len)
    )
    wet_sig = dry_burst.copy()
    wet_sig[onset_start + onset_len :] += tail_sig

    buf = AudioBuffer(np.vstack([wet_sig, wet_sig]).astype(np.float32))
    out = de_reverb(buf, amount=0.8, decay_ms=280.0, floor_db=-20.0)
    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))

    onset_slice = slice(onset_start, onset_start + onset_len)
    tail_slice = slice(
        onset_start + round(0.15 * SAMPLE_RATE), onset_start + round(0.65 * SAMPLE_RATE)
    )

    onset_in = float(np.max(np.abs(buf.data[:, onset_slice])))
    onset_out = float(np.max(np.abs(out.data[:, onset_slice])))
    assert onset_out >= onset_in * 0.75, "Direct onset should be largely preserved"

    tail_in = float(np.sqrt(np.mean(buf.data[:, tail_slice] ** 2)))
    tail_out = float(np.sqrt(np.mean(out.data[:, tail_slice] ** 2)))
    tail_drop_db = 20.0 * np.log10((tail_in + 1e-12) / (tail_out + 1e-12))
    assert tail_drop_db >= 4.0, (
        f"Expected >= 4 dB reverb tail reduction, got {tail_drop_db:.2f} dB"
    )


def test_de_plosive_attenuates_low_band_burst_and_preserves_mid_vocal_and_quiet_lows() -> (
    None
):
    dur = 0.8
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Steady 1 kHz vocal tone + loud 60 Hz plosive burst at 0.20s..0.28s
    vocal = 0.22 * np.sin(2.0 * np.pi * 1000.0 * t)
    b_start = round(0.20 * SAMPLE_RATE)
    b_len = round(0.08 * SAMPLE_RATE)
    tb = np.arange(b_len, dtype=np.float64) / SAMPLE_RATE
    plosive = np.zeros(n, dtype=np.float64)
    plosive[b_start : b_start + b_len] = (
        0.75 * np.hanning(b_len) * np.sin(2.0 * np.pi * 60.0 * tb)
    )

    sig = (vocal + plosive).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))

    out = de_plosive(
        buf,
        cutoff_hz=120.0,
        threshold_db=-18.0,
        max_cut_db=14.0,
        attack_ms=2.0,
        release_ms=60.0,
    )
    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))

    burst_in = AudioBuffer(buf.data[:, b_start : b_start + b_len])
    burst_out = AudioBuffer(out.data[:, b_start : b_start + b_len])
    low_in = _band_rms(burst_in, 30.0, 100.0)
    low_out = _band_rms(burst_out, 30.0, 100.0)
    low_drop_db = 20.0 * np.log10((low_in + 1e-12) / (low_out + 1e-12))
    assert low_drop_db >= 5.0, (
        f"Expected >= 5 dB plosive attenuation, got {low_drop_db:.2f} dB"
    )

    # 1 kHz vocal tone remains preserved
    mid_delta = abs(_tone_power_db(out, 1000.0) - _tone_power_db(buf, 1000.0))
    assert mid_delta < 0.5, f"1 kHz tone shifted by {mid_delta:.2f} dB"

    # Quiet low-frequency signal below threshold is untouched
    quiet_low = _sine_buf(
        60.0, duration_sec=0.3, amp=0.02
    )  # ~ -34 dBFS < -18 dB threshold
    quiet_out = de_plosive(
        quiet_low, cutoff_hz=120.0, threshold_db=-18.0, max_cut_db=14.0
    )
    assert np.allclose(quiet_out.data, quiet_low.data, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. FXChain integration, registry, catalog, presets, and validation
# ---------------------------------------------------------------------------


def test_fxchain_full_restoration_pipeline() -> None:
    buf = _sine_buf(330.0, duration_sec=0.4, amp=0.3)
    noisy = AudioBuffer((buf.data + _noise_buf(0.4, amp=0.03).data).astype(np.float32))
    chain = FXChain().de_hum().de_plosive().de_click().spectral_denoise().de_reverb()
    out = chain.process(noisy)
    assert out.shape == noisy.shape
    assert out.data.dtype == np.float32
    assert out.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(out.data))


def test_restoration_registry_catalog_and_preset_roundtrip() -> None:
    ec = effect_catalog()
    for name in RESTORATION_STAGES:
        assert name in FX_STAGE_REGISTRY
        assert name in ALLOWED_PRESET_STAGES
        desc = FX_STAGE_REGISTRY[name]
        assert desc.category == "restoration"
        assert desc.has_internal_mix is True
        assert name in ec
        assert ec[name]["category"] == "restoration"
        assert "restoration" in ec[name]["tags"]
        assert ec[name]["parameters"]

    # Querying catalog by "restoration" returns all five stages
    rest_cat = effect_catalog("restoration")
    for name in RESTORATION_STAGES:
        assert name in rest_cat

    # Declarative preset serialization & rebuild round-trip
    chain = (
        FXChain()
        .de_hum(base_hz=50.0, harmonics=4, depth_db=20.0)
        .de_plosive(cutoff_hz=110.0, max_cut_db=10.0)
        .de_click(sensitivity=0.6)
        .spectral_denoise(reduction_db=10.0, smoothing=0.5)
        .de_reverb(amount=0.4, decay_ms=200.0)
    )
    preset = preset_from_fx_chain(chain, name="restoration_test")
    rebuilt = build_fx_chain_from_preset(preset)
    src = _sine_buf(440.0, duration_sec=0.2)
    assert np.allclose(chain.process(src).data, rebuilt.process(src).data, atol=1e-6)


def test_studio_chain_restoration_presets_and_clear_voice_compat() -> None:
    assert "vocal_cleanup" in CHANNEL_CHAIN_PRESETS
    assert "field_restore" in CHANNEL_CHAIN_PRESETS
    assert "clear_voice" in CHANNEL_CHAIN_PRESETS

    src = _sine_buf(440.0, duration_sec=0.35, amp=0.3)
    for preset_name in ("vocal_cleanup", "field_restore"):
        chain = get_channel_chain(preset_name, bpm=120.0)
        assert isinstance(chain, FXChain)
        out = chain.process(src)
        assert out.shape == src.shape
        assert out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))
        assert out.rms_dbfs() > -45.0

    # Ensure clear_voice stage names remain unchanged for backward compatibility
    clear_voice_names = [s.name for s in get_channel_chain("clear_voice", bpm=120.0)]
    assert clear_voice_names == [
        "highpass",
        "peak_eq",
        "peak_eq",
        "lowpass",
        "compressor",
        "ducked_dark_echo",
    ]


def test_restoration_fail_fast_validation() -> None:
    with pytest.raises(ValueError, match="mix"):
        FXChain().spectral_denoise(mix=1.5)
    with pytest.raises(ValueError, match="base_hz"):
        FXChain().de_hum(base_hz=math.nan)
    with pytest.raises(ValueError, match="sensitivity"):
        FXChain().de_click(sensitivity=-0.1)
    with pytest.raises(ValueError, match="decay_ms"):
        FXChain().de_reverb(decay_ms=0.0)
    with pytest.raises(ValueError, match="cutoff_hz"):
        FXChain().de_plosive(cutoff_hz=10.0)
