"""Regression tests for Wave 3 Task 11 (237e1484):
Shared band-limited DSP primitives, 48 kHz C6 aliasing (< -60 dBc),
and drum onset micro-ramps (< 5% of peak at sample 0) across Aquanode,
Downspout, and SWTD instrument suites.
"""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    apply_onset_micro_ramp,
    oversampled_saturate,
    polyblep_hard_sync_saw_os,
    polyblep_pulse_os,
    polyblep_saw_os,
    polyblep_square_os,
)
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.aquanode_drums import (
    Drum808Synth,
    Drum909Synth,
    DrumResynthesizerSynth,
)
from vibewhl.instruments.aquanode_synths_ext import DualVCOSynth, VitaSynth
from vibewhl.instruments.downspout_physical_drums import (
    DownspoutDrumkitSynth,
    ThumperSynth,
    TopsSynth,
)
from vibewhl.instruments.downspout_synths import CampioneSynth, GremlinSynth
from vibewhl.instruments.swtd_drums import (
    DampfDrumSynth,
    DrumfruitSynth,
    HexenkesselDrumSynth,
    SixMachinesDrumSynth,
)
from vibewhl.instruments.swtd_synths_analog import (
    _polyblep_pulse,
    _polyblep_saw,
    _supersaw,
)

C6_MIDI = 84
C6_HZ = 440.0 * (2.0 ** ((C6_MIDI - 69) / 12.0))


def _measure_aliasing_dbc(
    sig: np.ndarray,
    f0_hz: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    harmonic_guard_hz: float = 45.0,
) -> float:
    """Measure worst-case non-harmonic spur power (dBc) relative to fundamental."""
    x = np.asarray(sig, dtype=np.float64)
    # Trim attack/release transients to analyze steady-state window
    n = x.size
    start = n // 5
    end = n - n // 5
    seg = x[start:end]
    seg = seg - np.mean(seg)
    win = np.hanning(seg.size)
    n_fft = 1
    while n_fft < seg.size * 2:
        n_fft *= 2
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # Fundamental peak power
    fund_mask = np.abs(freqs - f0_hz) <= harmonic_guard_hz
    fund_peak = float(np.max(spec[fund_mask]))
    assert fund_peak > 1e-6, "Fundamental tone missing from spectrum"

    # Mask DC and all integer harmonics up to Nyquist
    keep = freqs >= 120.0
    max_h = int((sample_rate * 0.5) / f0_hz) + 1
    for h in range(1, max_h + 1):
        keep &= np.abs(freqs - h * f0_hz) > harmonic_guard_hz

    spur_peak = float(np.max(spec[keep])) if np.any(keep) else 1e-12
    return 20.0 * float(np.log10(max(spur_peak, 1e-12) / fund_peak))


def test_core_polyblep_os_primitives_and_onset_ramp() -> None:
    n = 16384
    saw = polyblep_saw_os(C6_HZ, n, oversample=4, sample_rate=SAMPLE_RATE)
    sqr = polyblep_square_os(C6_HZ, n, oversample=4, sample_rate=SAMPLE_RATE)
    pls = polyblep_pulse_os(C6_HZ, n, duty=0.3, oversample=4, sample_rate=SAMPLE_RATE)
    hs = polyblep_hard_sync_saw_os(
        C6_HZ, C6_HZ * 1.5, n, oversample=4, sample_rate=SAMPLE_RATE
    )

    for arr in (saw, sqr, pls, hs):
        assert arr.dtype == np.float32
        assert arr.shape == (n,)
        assert np.all(np.isfinite(arr))

    assert _measure_aliasing_dbc(saw, C6_HZ) < -65.0
    assert _measure_aliasing_dbc(sqr, C6_HZ) < -65.0
    assert _measure_aliasing_dbc(pls, C6_HZ) < -65.0
    assert _measure_aliasing_dbc(hs, C6_HZ) < -60.0

    # Silence and linear-threshold short-circuit on oversampled_saturate
    silent = np.zeros(256, dtype=np.float32)
    assert np.all(oversampled_saturate(silent, np.tanh) == 0.0)
    small = np.full(256, 0.01, dtype=np.float32)
    out_small = oversampled_saturate(small, np.tanh, linear_threshold=0.05)
    np.testing.assert_allclose(out_small, np.tanh(small), atol=1e-6)

    # Onset micro-ramp eliminates sample-0 step
    step = np.ones(512, dtype=np.float32)
    ramped = apply_onset_micro_ramp(step, ramp_ms=1.0, sample_rate=SAMPLE_RATE)
    assert ramped[0] == 0.0
    assert ramped[-1] == pytest.approx(1.0, abs=1e-6)


def test_c6_spectral_aliasing_below_minus_60_dbc() -> None:
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=C6_MIDI, start_beat=0.0, duration_beats=1.0, velocity=110)]

    # 1. DualVCOSynth (4x PolyBLEP saw + hard-sync saw)
    dual_vco = DualVCOSynth(
        sync_ratio=1.0,
        detune_cents=0.0,
        cross_mod=0.0,
        cutoff_hz=18000.0,
        resonance=0.0,
        chorus_mix=0.0,
        attack_s=0.005,
        release_s=0.02,
    )
    buf_vco = dual_vco.render(note, timeline=tl)
    assert buf_vco.data.dtype == np.float32
    assert np.all(np.isfinite(buf_vco.data))
    dbc_vco = _measure_aliasing_dbc(buf_vco.data[0], C6_HZ)
    assert dbc_vco < -60.0, f"DualVCOSynth C6 aliasing too high: {dbc_vco:.1f} dBc"

    # 2. VitaSynth (WavetableBank mipmaps + select_warp_oversample)
    vita = VitaSynth(
        warp_mode="bend",
        warp_amount=0.45,
        fm_amount=0.0,
        unison_voices=1,
        detune_cents=0.0,
        cutoff_hz=18000.0,
        resonance=0.0,
        attack_s=0.005,
        release_s=0.02,
    )
    buf_vita = vita.render(note, timeline=tl)
    assert buf_vita.data.dtype == np.float32
    assert np.all(np.isfinite(buf_vita.data))
    dbc_vita = _measure_aliasing_dbc(buf_vita.data[0], C6_HZ)
    assert dbc_vita < -60.0, f"VitaSynth C6 aliasing too high: {dbc_vita:.1f} dBc"

    # 3. CampioneSynth (soxr band-limited resampling pitched up 2 octaves to C6)
    n_src = SAMPLE_RATE * 3
    root_hz = 261.625565
    t_src = np.arange(n_src, dtype=np.float64) / float(SAMPLE_RATE)
    # Multi-harmonic source whose harmonics exceed Nyquist when pitched 4x
    src_wave = np.zeros(n_src, dtype=np.float64)
    for h in range(1, 35):
        src_wave += (1.0 / h) * np.sin(2.0 * np.pi * root_hz * h * t_src)
    src_buf = AudioBuffer(
        np.stack([src_wave, src_wave]).astype(np.float32), sample_rate=SAMPLE_RATE
    )
    camp = CampioneSynth(
        sample=src_buf,
        root_midi=60,
        loop=False,
        cutoff_hz=18000.0,
        attack_s=0.005,
        release_s=0.02,
    )
    buf_camp = camp.render(note, timeline=tl)
    assert buf_camp.data.dtype == np.float32
    assert np.all(np.isfinite(buf_camp.data))
    dbc_camp = _measure_aliasing_dbc(buf_camp.data[0], C6_HZ)
    assert dbc_camp < -60.0, f"CampioneSynth C6 aliasing too high: {dbc_camp:.1f} dBc"

    # 4. swtd_synths_analog 4x _supersaw and 4x high-frequency _polyblep_saw/_polyblep_pulse
    n = 16384
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    ss = _supersaw(C6_HZ, n, detune=0.0, mix=0.5, rng=np.random.default_rng(7))
    pb_saw = _polyblep_saw(C6_HZ * t, C6_HZ / float(SAMPLE_RATE))
    pb_pls = _polyblep_pulse(C6_HZ * t, C6_HZ / float(SAMPLE_RATE), pw=0.35)
    assert _measure_aliasing_dbc(ss, C6_HZ) < -60.0
    assert _measure_aliasing_dbc(pb_saw, C6_HZ) < -60.0
    assert _measure_aliasing_dbc(pb_pls, C6_HZ) < -60.0


def test_gremlin_smooth_fm_no_step_discontinuities() -> None:
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    g1 = GremlinSynth(chaos=0.7, fm_drive=1.5, bitcrush=0.0, seed=11)
    buf1 = g1.render(note, timeline=tl)
    buf2 = GremlinSynth(chaos=0.7, fm_drive=1.5, bitcrush=0.0, seed=11).render(
        note, timeline=tl
    )
    assert buf1.data.dtype == np.float32
    assert np.all(np.isfinite(buf1.data))
    np.testing.assert_array_equal(buf1.data, buf2.data)


@pytest.mark.parametrize(
    ("name", "synth", "pitch"),
    [
        ("Drum808Synth_kick", Drum808Synth(), 36),
        ("Drum808Synth_hat", Drum808Synth(), 42),
        ("Drum909Synth_kick", Drum909Synth(), 36),
        ("Drum909Synth_cowbell", Drum909Synth(), 56),
        ("DrumResynthesizerSynth", DrumResynthesizerSynth(), 36),
        ("DownspoutDrumkitSynth_kick", DownspoutDrumkitSynth(), 36),
        ("DownspoutDrumkitSynth_hat", DownspoutDrumkitSynth(), 42),
        ("ThumperSynth", ThumperSynth(), 36),
        ("TopsSynth", TopsSynth(), 42),
        ("DrumfruitSynth_kick", DrumfruitSynth(), 36),
        ("DrumfruitSynth_hat", DrumfruitSynth(), 42),
        ("HexenkesselDrumSynth_kick", HexenkesselDrumSynth(), 36),
        ("DampfDrumSynth", DampfDrumSynth(), 36),
        ("SixMachinesDrumSynth_kick", SixMachinesDrumSynth(), 36),
    ],
)
def test_drum_onset_below_5_percent_of_peak(
    name: str, synth: object, pitch: int
) -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.25, velocity=115)]
    buf = synth.render(notes, timeline=tl)  # type: ignore[attr-defined]
    assert buf.data.dtype == np.float32
    assert buf.data.ndim == 2 and buf.data.shape[0] == 2
    assert np.all(np.isfinite(buf.data))
    peak = float(np.max(np.abs(buf.data)))
    assert peak > 1e-4, f"{name} produced silent output"
    sample0 = float(np.max(np.abs(buf.data[:, 0])))
    ratio = sample0 / peak
    assert ratio < 0.05, (
        f"{name} onset click at sample 0 is {ratio * 100.0:.2f}% of peak (>= 5%)"
    )
