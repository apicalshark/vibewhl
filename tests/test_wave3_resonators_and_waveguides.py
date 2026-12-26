"""Regression tests for Wave 3 Tasks 7 (resonator tails + safety fade-out) and 10 (waveguide/comb)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.dsp import fractional_comb_filter, karplus_strong_waveguide
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments import PhysicalSynth
from vibewhl.instruments.aquanode_physical import (
    AcousticGuitarSynth,
    ElectricGuitarSynth,
    PluckHarpSynth,
    SitarSynth,
    _karplus_strong_pluck,
)
from vibewhl.instruments.downspout_physical_drums import (
    FontanaSynth,
    MokaSynth,
    PlankSynth,
    ThumperSynth,
    TopsSynth,
)
from vibewhl.instruments.faust_synths import Synth, _preset_release_seconds
from vibewhl.instruments.swtd_synths_analog import _comb_filter


def _measure_fundamental_hz(
    sig: np.ndarray, expected_hz: float, sr: int = SAMPLE_RATE
) -> float:
    """Estimate peak frequency near expected_hz using zero-padded Hann FFT + parabolic interp."""
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim == 2:
        x = 0.5 * (x[0] + x[1])
    # Skip initial 50 ms transient
    start = min(int(0.05 * sr), max(0, x.size // 4))
    seg = x[start:]
    if seg.size < 2048:
        seg = x
    win = np.hanning(seg.size)
    n_fft = 1 << math.ceil(math.log2(max(seg.size * 4, 32768)))
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    lo = max(1, int(np.searchsorted(freqs, expected_hz * 0.85)))
    hi = min(spec.size - 2, int(np.searchsorted(freqs, expected_hz * 1.15)))
    idx = lo + int(np.argmax(spec[lo:hi]))
    # Parabolic log-mag refinement
    y0 = math.log(max(float(spec[idx - 1]), 1e-15))
    y1 = math.log(max(float(spec[idx]), 1e-15))
    y2 = math.log(max(float(spec[idx + 1]), 1e-15))
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
    return float((idx + delta) * sr / n_fft)


# ------------------------------------------------------------------ Task 7 tests


def test_preset_release_seconds_detects_resonator_decays() -> None:
    """_preset_release_seconds inspects decay_s/decay sliders and pm.modeFilter literals."""
    gong = Synth("gamelan_gong")
    rel_gong = _preset_release_seconds(gong.dsp_code, gong.params)
    assert rel_gong >= 4.5

    bell = PhysicalSynth("tubular_bell")
    rel_bell = _preset_release_seconds(bell.dsp_code, bell.params)
    assert rel_bell >= 1.3

    rel_override = _preset_release_seconds(bell.dsp_code, {"decay_s": 4.2})
    assert math.isclose(rel_override, 4.2, abs_tol=1e-3)


@pytest.mark.parametrize(
    "cls,preset",
    [
        (PhysicalSynth, "glass_harp"),
        (PhysicalSynth, "bowed_cello"),
        (PhysicalSynth, "tubular_bell"),
        (Synth, "gamelan_gong"),
    ],
)
def test_faust_resonators_default_final_sample_below_minus_60_dbfs(
    cls: type, preset: str
) -> None:
    """Default renders of PhysicalSynth resonators and gamelan_gong finish below -60 dBFS."""
    tl = Timeline(bpm=120.0)
    note = NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=105)
    buf = cls(preset).render([note], timeline=tl)
    assert buf.num_samples > SAMPLE_RATE
    final_amp = float(np.max(np.abs(buf.data[:, -1])))
    assert final_amp < 1e-3, f"{preset} final_amp={final_amp} >= -60 dBFS"


def test_faust_explicit_duration_preserves_length_and_fades_out() -> None:
    """Explicit duration_seconds preserves exact sample count while fading boundary cleanly."""
    tl = Timeline(bpm=120.0)
    note = NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=105)
    buf = Synth("gamelan_gong").render([note], timeline=tl, duration_seconds=0.4)
    assert buf.num_samples == round(0.4 * SAMPLE_RATE)
    assert float(np.max(np.abs(buf.data[:, -1]))) < 1e-4


@pytest.mark.parametrize(
    "synth_cls",
    [ThumperSynth, FontanaSynth, MokaSynth, PlankSynth, TopsSynth],
)
def test_downspout_resonators_finish_below_minus_60_dbfs(synth_cls: type) -> None:
    """Downspout physical drums/resonators use multi-tau tails and finish below -60 dBFS."""
    tl = Timeline(bpm=120.0)
    note = NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=105)
    synth = synth_cls()
    buf = synth.render([note], timeline=tl)
    final_amp = float(np.max(np.abs(buf.data[:, -1])))
    assert final_amp < 1e-3, f"{synth_cls.__name__} final_amp={final_amp}"

    # Explicit short duration must preserve exact length and apply safety fade-out.
    buf_short = synth.render([note], timeline=tl, duration_seconds=0.25)
    assert buf_short.num_samples == round(0.25 * SAMPLE_RATE)
    assert float(np.max(np.abs(buf_short.data[:, -1]))) < 1e-4


# ------------------------------------------------------------------ Task 10 tests


@pytest.mark.parametrize("midi_note", [48, 60, 72, 84, 96])
def test_karplus_strong_waveguide_pitch_within_1_cent_and_clean_onset(
    midi_note: int,
) -> None:
    """karplus_strong_waveguide stays within 1.0 cent across MIDI 48-96 with out[0]==0."""
    target_hz = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
    rng = np.random.default_rng(7)
    sig = _karplus_strong_pluck(
        target_hz, SAMPLE_RATE, damping=0.996, brightness=0.8, pick_pos=0.25, rng=rng
    )
    assert sig.shape == (SAMPLE_RATE,)
    assert float(sig[0]) == 0.0
    peak = float(np.max(np.abs(sig)))
    assert abs(float(sig[1])) < 0.01 * peak

    measured_hz = _measure_fundamental_hz(sig, target_hz)
    cents_err = abs(1200.0 * math.log2(measured_hz / target_hz))
    assert cents_err < 1.0, (
        f"MIDI {midi_note} ({target_hz:.2f} Hz): measured {measured_hz:.2f} Hz "
        f"(err={cents_err:.3f} cents)"
    )


@pytest.mark.parametrize(
    "synth_cls",
    [AcousticGuitarSynth, ElectricGuitarSynth, SitarSynth, PluckHarpSynth],
)
def test_plucked_instruments_pitch_accuracy_at_high_register(synth_cls: type) -> None:
    """Plucked instruments delegating to karplus_strong_waveguide stay in tune at C6 (MIDI 84)."""
    tl = Timeline(bpm=120.0)
    midi = 84
    target_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    note = NoteEvent(pitch=midi, start_beat=0.0, duration_beats=1.0, velocity=110)
    buf = synth_cls().render([note], timeline=tl, duration_seconds=0.8)
    measured_hz = _measure_fundamental_hz(buf.data, target_hz)
    cents_err = abs(1200.0 * math.log2(measured_hz / target_hz))
    assert cents_err < 2.0, f"{synth_cls.__name__} err={cents_err:.2f} cents"


def test_fractional_comb_filter_harmonic_alignment_and_2d() -> None:
    """_comb_filter aligns fractional-delay comb resonances accurately on 1-D and 2-D inputs."""
    n = SAMPLE_RATE // 2
    imp = np.zeros(n, dtype=np.float64)
    imp[0] = 1.0
    target_hz = 1046.5022612023945  # C6 (non-integer delay 45.867 samples at 48 kHz)
    out_1d = _comb_filter(imp, target_hz, feedback=0.9, invert=False)
    assert out_1d.shape == (n,)
    assert np.all(np.isfinite(out_1d))

    measured_hz = _measure_fundamental_hz(out_1d, target_hz)
    cents_err = abs(1200.0 * math.log2(measured_hz / target_hz))
    assert cents_err < 1.0, f"comb filter err={cents_err:.2f} cents"

    # 2-D stereo parity
    imp_2d = np.vstack([imp, imp])
    out_2d = fractional_comb_filter(imp_2d, float(SAMPLE_RATE) / target_hz, -0.85)
    assert out_2d.shape == (2, n)
    assert np.allclose(out_2d[0], out_2d[1], atol=1e-12)


def test_karplus_strong_waveguide_deterministic() -> None:
    """karplus_strong_waveguide is bit-deterministic for identical seeds."""
    exc_a = np.random.default_rng(99).uniform(-1.0, 1.0, size=109)
    exc_b = np.random.default_rng(99).uniform(-1.0, 1.0, size=109)
    a = karplus_strong_waveguide(exc_a, 440.0, n_samples=4096)
    b = karplus_strong_waveguide(exc_b, 440.0, n_samples=4096)
    assert np.array_equal(a, b)
