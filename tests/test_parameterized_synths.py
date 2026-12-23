"""Tests for parameterized Faust synths: SubtractiveSynth, FMSynth, and DrawbarOrgan."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AutomationLane,
    CCEvent,
    NoteEvent,
    PitchBendEvent,
    Session,
    Synth,
    Timeline,
)
from vibewhl.core.catalog import instrument_catalog
from vibewhl.instruments import clear_faust_compile_cache, faust_compile_cache_stats
from vibewhl.instruments.parameterized_synths import (
    FM_ALGORITHMS,
    FM_PRESETS,
    ORGAN_PRESETS,
    SUBTRACTIVE_PRESETS,
    DrawbarOrgan,
    FMOperator,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.theory import TuningSystem


def _spectral_centroid_hz(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    mono = np.mean(audio, axis=0).astype(np.float64)
    if mono.size == 0:
        return 0.0
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    total = float(np.sum(mag))
    if total <= 1e-12:
        return 0.0
    return float(np.sum(freqs * mag) / total)


def _peak_freq_hz(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    mono = np.mean(audio, axis=0).astype(np.float64)
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    return float(freqs[int(np.argmax(mag))])


def _assert_canonical_clean(buf, expected_samples: int) -> None:
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.shape == (2, expected_samples)
    assert np.all(np.isfinite(buf.data)), "Audio contains NaN or Inf"
    assert float(np.max(np.abs(buf.data))) <= 1.05, "Audio clipped above ceiling"
    assert buf.peak_dbfs() > -45.0, "Audio render is unexpectedly silent"


# ---------------------------------------------------------------------------
# 1. Starter presets & canonical polyphonic rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", sorted(SUBTRACTIVE_PRESETS))
def test_subtractive_presets_render_polyphonic(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=105),
        NoteEvent(pitch=55, start_beat=0.125, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=60, start_beat=0.25, duration_beats=0.5, velocity=90),
    ]
    synth = SubtractiveSynth.from_preset(preset)
    buf = synth.render(notes, timeline=tl, duration_beats=1.0)
    _assert_canonical_clean(buf, tl.beats_to_samples(1.0))


@pytest.mark.parametrize("preset", sorted(FM_PRESETS))
def test_fm_presets_render_polyphonic(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=0.5, velocity=90),
    ]
    synth = FMSynth.from_preset(preset)
    buf = synth.render(notes, timeline=tl, duration_beats=1.0)
    _assert_canonical_clean(buf, tl.beats_to_samples(1.0))


@pytest.mark.parametrize("preset", sorted(ORGAN_PRESETS))
def test_organ_presets_render_polyphonic(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=57, start_beat=0.0, duration_beats=0.6, velocity=100),
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.6, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.6, velocity=100),
    ]
    organ = DrawbarOrgan.from_preset(preset)
    buf = organ.render(notes, timeline=tl, duration_beats=1.0)
    _assert_canonical_clean(buf, tl.beats_to_samples(1.0))


# ---------------------------------------------------------------------------
# 2. SubtractiveSynth: waveforms, filter modes, unison, modulation matrix
# ---------------------------------------------------------------------------


def test_subtractive_waveforms_produce_distinct_spectra() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=110)]
    waveforms = ("sine", "tri", "square", "pwm", "saw")
    renders: dict[str, np.ndarray] = {}
    centroids: dict[str, float] = {}

    for wf in waveforms:
        synth = SubtractiveSynth(
            osc1_waveform=wf,
            osc1_level=1.0,
            osc1_pw=0.2,
            osc2_level=0.0,
            sub_level=0.0,
            noise_level=0.0,
            filter_mode="lp12",
            cutoff=14000.0,
            resonance=0.0,
            filter_env_amount=0.0,
            filter_keytrack=0.0,
        )
        buf = synth.render(notes, timeline=tl, duration_beats=0.5)
        _assert_canonical_clean(buf, tl.beats_to_samples(0.5))
        renders[wf] = buf.data
        centroids[wf] = _spectral_centroid_hz(buf.data)

    # Sine should have the lowest spectral centroid; saw/pwm/square much brighter
    assert centroids["sine"] < centroids["tri"] < centroids["saw"]
    for i, wf_a in enumerate(waveforms):
        for wf_b in waveforms[i + 1 :]:
            diff = float(np.mean(np.abs(renders[wf_a] - renders[wf_b])))
            assert diff > 0.005, f"Waveforms {wf_a} and {wf_b} rendered too similarly"


def test_subtractive_filter_modes_produce_distinct_spectra() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=110)]
    centroids: dict[str, float] = {}
    for mode in ("lp24", "lp12", "bp12", "hp12"):
        synth = SubtractiveSynth(
            osc1_waveform="saw",
            osc2_level=0.0,
            sub_level=0.0,
            filter_mode=mode,
            cutoff=900.0,
            resonance=0.35,
            filter_env_amount=0.0,
            filter_keytrack=0.0,
        )
        buf = synth.render(notes, timeline=tl, duration_beats=0.5)
        _assert_canonical_clean(buf, tl.beats_to_samples(0.5))
        centroids[mode] = _spectral_centroid_hz(buf.data)

    # Lowpass < Bandpass < Highpass spectral centroid
    assert centroids["lp24"] < centroids["lp12"]
    assert centroids["lp12"] < centroids["hp12"]
    assert centroids["lp24"] < centroids["bp12"] < centroids["hp12"]


def test_subtractive_unison_and_modulation_matrix() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=52, start_beat=0.0, duration_beats=1.5, velocity=110)]

    # Unison detune creates stereo spread (L != R)
    uni = SubtractiveSynth(unison_voices=3, unison_detune_cents=18.0, unison_spread=0.9)
    buf_uni = uni.render(notes, timeline=tl, duration_beats=1.5)
    _assert_canonical_clean(buf_uni, tl.beats_to_samples(1.5))
    assert float(np.mean(np.abs(buf_uni.data[0] - buf_uni.data[1]))) > 0.01

    # Modulation matrix: CC1 vibrato via LFO1 -> pitch and CC1 -> cutoff
    mod_synth = SubtractiveSynth(
        osc1_waveform="saw",
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=600.0,
        filter_env_amount=0.0,
        lfo1_rate=6.0,
        mod_routes=[
            SynthModRoute("lfo1", "pitch", 0.05, via="cc1"),
            SynthModRoute("cc1", "cutoff", 0.6),
        ],
    )
    buf_cc0 = mod_synth.render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        cc_events=[CCEvent(controller=1, value=0, beat=0.0)],
    )
    buf_cc127 = mod_synth.render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        cc_events=[CCEvent(controller=1, value=127, beat=0.0)],
    )
    assert (
        _spectral_centroid_hz(buf_cc127.data)
        > _spectral_centroid_hz(buf_cc0.data) * 1.4
    )


# ---------------------------------------------------------------------------
# 3. FMSynth: 8 algorithms, ratios, feedback, velocity scaling, mod matrix
# ---------------------------------------------------------------------------


def test_fm_all_eight_algorithms_compile_and_differ() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=57, start_beat=0.0, duration_beats=0.5, velocity=115)]
    ops = {
        "op1": FMOperator(
            ratio=1.0, level=0.85, attack=0.002, decay=0.4, sustain=0.6, release=0.2
        ),
        "op2": FMOperator(
            ratio=2.0, level=0.75, attack=0.002, decay=0.4, sustain=0.6, release=0.2
        ),
        "op3": FMOperator(
            ratio=3.5, level=0.65, attack=0.002, decay=0.4, sustain=0.6, release=0.2
        ),
        "op4": FMOperator(
            ratio=5.0,
            level=0.6,
            attack=0.002,
            decay=0.4,
            sustain=0.6,
            release=0.2,
            feedback=0.3,
        ),
    }
    renders: dict[int, np.ndarray] = {}
    for algo_id in FM_ALGORITHMS:
        fm = FMSynth(algorithm=algo_id, mod_index=2.2, **ops)
        buf = fm.render(notes, timeline=tl, duration_beats=0.5)
        _assert_canonical_clean(buf, tl.beats_to_samples(0.5))
        renders[algo_id] = buf.data

    # Every pair of the 8 algorithms must produce a measurably distinct waveform
    for i in range(1, 9):
        for j in range(i + 1, 9):
            diff = float(np.mean(np.abs(renders[i] - renders[j])))
            assert diff > 0.002, f"FM algorithms {i} and {j} rendered too similarly"


def test_fm_ratio_feedback_velocity_and_mod_matrix() -> None:
    tl = Timeline(bpm=120.0)
    note_hi = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=125)]
    note_lo = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=30)]

    # Ratio change changes spectral centroid
    fm_harm = FMSynth(
        algorithm=5,
        op1=FMOperator(ratio=1.0, level=0.9, velocity_sens=0.0),
        op2=FMOperator(ratio=1.0, level=0.7, velocity_sens=0.9),
        op3=FMOperator(ratio=1.0, level=0.0),
        op4=FMOperator(ratio=1.0, level=0.0),
        mod_index=2.5,
    )
    fm_inharm = FMSynth(
        algorithm=5,
        op1=FMOperator(ratio=1.0, level=0.9, velocity_sens=0.0),
        op2=FMOperator(ratio=7.13, level=0.7, velocity_sens=0.9),
        op3=FMOperator(ratio=1.0, level=0.0),
        op4=FMOperator(ratio=1.0, level=0.0),
        mod_index=2.5,
    )
    buf_harm = fm_harm.render(note_hi, timeline=tl, duration_beats=1.0)
    buf_inharm = fm_inharm.render(note_hi, timeline=tl, duration_beats=1.0)
    assert (
        _spectral_centroid_hz(buf_inharm.data)
        > _spectral_centroid_hz(buf_harm.data) * 1.5
    )

    # Velocity-scaled modulation index: higher velocity -> brighter spectrum
    buf_lo = fm_inharm.render(note_lo, timeline=tl, duration_beats=1.0)
    assert (
        _spectral_centroid_hz(buf_inharm.data)
        > _spectral_centroid_hz(buf_lo.data) * 1.3
    )

    # Feedback on op4 increases brightness without NaN/Inf even at extreme feedback
    fm_fb0 = FMSynth(
        algorithm=8,
        op1=FMOperator(level=0.0),
        op2=FMOperator(level=0.0),
        op3=FMOperator(level=0.0),
        op4=FMOperator(ratio=1.0, level=0.9),
        feedback=0.0,
    )
    fm_fb_max = FMSynth(
        algorithm=8,
        op1=FMOperator(level=0.0),
        op2=FMOperator(level=0.0),
        op3=FMOperator(level=0.0),
        op4=FMOperator(ratio=1.0, level=0.9),
        feedback=2.5,
    )
    buf_fb0 = fm_fb0.render(note_hi, timeline=tl, duration_beats=1.0)
    buf_fb_max = fm_fb_max.render(note_hi, timeline=tl, duration_beats=1.0)
    _assert_canonical_clean(buf_fb_max, tl.beats_to_samples(1.0))
    assert (
        _spectral_centroid_hz(buf_fb_max.data)
        > _spectral_centroid_hz(buf_fb0.data) * 1.4
    )

    # Mod matrix CC1 -> op2_level
    fm_mod = FMSynth(
        algorithm=5,
        op1=FMOperator(ratio=1.0, level=0.9, velocity_sens=0.0),
        op2=FMOperator(ratio=5.0, level=0.0, velocity_sens=0.0),
        op3=FMOperator(level=0.0),
        op4=FMOperator(level=0.0),
        mod_index=3.0,
        mod_routes=[SynthModRoute("cc1", "op2_level", 0.9)],
    )
    b0 = fm_mod.render(
        note_hi,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=1, value=0, beat=0.0)],
    )
    b1 = fm_mod.render(
        note_hi,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=1, value=127, beat=0.0)],
    )
    assert _spectral_centroid_hz(b1.data) > _spectral_centroid_hz(b0.data) * 1.5


def _blackman_harris_window(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return (
        0.35875
        - 0.48829 * np.cos(2.0 * np.pi * k / (n - 1))
        + 0.14128 * np.cos(4.0 * np.pi * k / (n - 1))
        - 0.01168 * np.cos(6.0 * np.pi * k / (n - 1))
    )


def _nyquist_band_peak_dbc(
    audio: np.ndarray, *, sr: int = SAMPLE_RATE, low_hz: float = 23500.0
) -> float:
    mono = np.mean(audio, axis=0).astype(np.float64)
    seg = mono[int(mono.size * 0.25) : int(mono.size * 0.75)]
    mag = np.abs(np.fft.rfft(seg * _blackman_harris_window(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    peak_all = float(np.max(mag)) + 1e-30
    nyq_mags = mag[freqs >= low_hz]
    nyq_peak = float(np.max(nyq_mags)) + 1e-30
    return float(20.0 * np.log10(nyq_peak / peak_all))


def _harmonic_aliasing_peak_dbc(
    audio: np.ndarray,
    fundamental_hz: float,
    *,
    sr: int = SAMPLE_RATE,
    guard_hz: float = 40.0,
) -> float:
    mono = np.mean(audio, axis=0).astype(np.float64)
    seg = mono[int(mono.size * 0.25) : int(mono.size * 0.75)]
    mag = np.abs(np.fft.rfft(seg * _blackman_harris_window(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    peak_all = float(np.max(mag)) + 1e-30
    mask = freqs >= 50.0
    max_harmonic = int((sr / 2.0) / fundamental_hz) + 2
    for k in range(1, max_harmonic):
        mask &= np.abs(freqs - k * fundamental_hz) > guard_hz
    alias_peak = float(np.max(mag[mask])) + 1e-30
    return float(20.0 * np.log10(alias_peak / peak_all))


def test_fm_defaults_to_4x_oversampling_and_preserves_overrides() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    fm_default = FMSynth()
    assert fm_default.oversample == 4
    assert "mem" in fm_default.dsp_code

    for preset in sorted(FM_PRESETS):
        assert FMSynth.from_preset(preset).oversample == 4
        assert FMSynth(preset=preset).oversample == 4

    # SubtractiveSynth also defaults to 4x oversampling (#174); DrawbarOrgan stays 1x
    assert SubtractiveSynth().oversample == 4
    assert DrawbarOrgan().oversample == 1

    # Explicit overrides in constructor, from_preset, and render remain supported
    for factor in (1, 2, 4):
        fm_ctor = FMSynth(oversample=factor)
        assert fm_ctor.oversample == factor
        fm_preset = FMSynth.from_preset("fm_brass", oversample=factor)
        assert fm_preset.oversample == factor
        buf = fm_default.render(
            notes, timeline=tl, duration_beats=0.5, oversample=factor
        )
        _assert_canonical_clean(buf, tl.beats_to_samples(0.5))


@pytest.mark.parametrize("preset", ("fm_brass", "fm_bass"))
@pytest.mark.parametrize("pitch", (60, 72, 84))
def test_fm_presets_no_nyquist_spike_across_c4_to_c6(preset: str, pitch: int) -> None:
    tl = Timeline(bpm=120.0)
    synth = FMSynth.from_preset(preset)
    buf = synth.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.5, velocity=110)],
        timeline=tl,
        duration_beats=2.0,
    )
    _assert_canonical_clean(buf, tl.beats_to_samples(2.0))
    nyq_dbc = _nyquist_band_peak_dbc(buf.data)
    assert nyq_dbc < -80.0, (
        f"{preset} MIDI {pitch} emitted {nyq_dbc:.2f} dBc near Nyquist"
    )


def test_fm_op4_feedback_sweep_enriches_harmonics_without_nyquist_oscillation() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.75, velocity=127)]

    def _make_op4_only(fb: float, *, oversample: int = 4) -> FMSynth:
        return FMSynth(
            algorithm=8,
            op1=FMOperator(level=0.0),
            op2=FMOperator(level=0.0),
            op3=FMOperator(level=0.0),
            op4=FMOperator(
                ratio=1.0, level=0.9, attack=0.005, decay=0.1, sustain=1.0, release=0.1
            ),
            feedback=fb,
            stereo_spread=0.0,
            oversample=oversample,
        )

    buf_0 = _make_op4_only(0.0).render(notes, timeline=tl, duration_beats=0.8)
    c0 = _spectral_centroid_hz(buf_0.data)

    prev_centroid = c0
    for fb in (0.50, 0.70):
        buf = _make_op4_only(fb).render(notes, timeline=tl, duration_beats=0.8)
        _assert_canonical_clean(buf, tl.beats_to_samples(0.8))
        centroid = _spectral_centroid_hz(buf.data)
        assert centroid > prev_centroid * 1.15, (
            f"Expected harmonic enrichment at feedback={fb}"
        )
        prev_centroid = centroid
        nyq_dbc = _nyquist_band_peak_dbc(buf.data)
        assert nyq_dbc < -80.0, (
            f"Op4 feedback={fb} emitted {nyq_dbc:.2f} dBc near Nyquist"
        )

    # Even at oversample=1, 2-sample averaged feedback suppresses period-2 Nyquist bifurcation
    buf_os1_50 = _make_op4_only(0.50, oversample=1).render(
        notes, timeline=tl, duration_beats=0.8
    )
    assert _nyquist_band_peak_dbc(buf_os1_50.data) < -80.0

    # At the 0.92 clamp limit, output remains finite, rich, and free of period-2 oscillation
    buf_92 = _make_op4_only(0.92).render(notes, timeline=tl, duration_beats=0.8)
    _assert_canonical_clean(buf_92, tl.beats_to_samples(0.8))
    assert _spectral_centroid_hz(buf_92.data) > prev_centroid
    assert _nyquist_band_peak_dbc(buf_92.data, low_hz=23800.0) < -80.0


@pytest.mark.parametrize(("pitch", "f0_hz"), ((72, 523.2511306), (84, 1046.5022612)))
def test_fm_two_operator_aliasing_below_minus_80_dbc_on_c5_and_c6(
    pitch: int, f0_hz: float
) -> None:
    tl = Timeline(bpm=120.0)
    fm = FMSynth(
        algorithm=5,
        op1=FMOperator(
            ratio=1.0,
            level=0.9,
            velocity_sens=0.0,
            attack=0.005,
            decay=0.1,
            sustain=1.0,
            release=0.1,
        ),
        op2=FMOperator(
            ratio=4.0,
            level=1.0,
            velocity_sens=0.0,
            attack=0.005,
            decay=0.1,
            sustain=1.0,
            release=0.1,
        ),
        op3=FMOperator(level=0.0),
        op4=FMOperator(level=0.0),
        feedback=0.0,
        mod_index=3.0,
        stereo_spread=0.0,
    )
    buf = fm.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.75, velocity=127)],
        timeline=tl,
        duration_beats=0.8,
    )
    _assert_canonical_clean(buf, tl.beats_to_samples(0.8))
    alias_dbc = _harmonic_aliasing_peak_dbc(buf.data, f0_hz)
    assert alias_dbc < -80.0, (
        f"2-op FM MIDI {pitch} aliasing peak {alias_dbc:.2f} dBc exceeded -80 dBc"
    )


# ---------------------------------------------------------------------------
# 4. DrawbarOrgan: registrations, key click, 2nd/3rd percussion, vibrato/chorus, rotary
# ---------------------------------------------------------------------------


def test_drawbar_organ_registrations_percussion_and_rotary() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=110)]

    # Drawbar registration: 16' only vs 1' only
    org_sub = DrawbarOrgan(
        drawbars=(8, 0, 0, 0, 0, 0, 0, 0, 0),
        key_click=0.0,
        percussion_level=0.0,
        vibrato_mode="off",
        rotary_depth=0.0,
        drive=1.0,
    )
    org_high = DrawbarOrgan(
        drawbars=(0, 0, 0, 0, 0, 0, 0, 0, 8),
        key_click=0.0,
        percussion_level=0.0,
        vibrato_mode="off",
        rotary_depth=0.0,
        drive=1.0,
    )
    buf_sub = org_sub.render(notes, timeline=tl, duration_beats=1.5)
    buf_high = org_high.render(notes, timeline=tl, duration_beats=1.5)
    _assert_canonical_clean(buf_sub, tl.beats_to_samples(1.5))
    _assert_canonical_clean(buf_high, tl.beats_to_samples(1.5))
    # 16' is 0.5x (~130.8 Hz), 1' is 8x (~2093 Hz) -> ~16x higher peak frequency
    assert _peak_freq_hz(buf_high.data) > _peak_freq_hz(buf_sub.data) * 10.0

    # 2nd vs 3rd harmonic percussion
    org_p2 = DrawbarOrgan(
        drawbars=(0, 0, 8, 0, 0, 0, 0, 0, 0),
        key_click=0.0,
        percussion_harmonic=2,
        percussion_level=0.9,
        rotary_depth=0.0,
    )
    org_p3 = DrawbarOrgan(
        drawbars=(0, 0, 8, 0, 0, 0, 0, 0, 0),
        key_click=0.0,
        percussion_harmonic=3,
        percussion_level=0.9,
        rotary_depth=0.0,
    )
    buf_p2 = org_p2.render(notes, timeline=tl, duration_beats=0.5)
    buf_p3 = org_p3.render(notes, timeline=tl, duration_beats=0.5)
    assert (
        _spectral_centroid_hz(buf_p3.data) > _spectral_centroid_hz(buf_p2.data) * 1.05
    )

    # Rotary speed automation changes output measurably
    org_rot = DrawbarOrgan.from_preset("jazz_888", rotary_depth=0.75)
    buf_slow = org_rot.render(notes, timeline=tl, duration_beats=2.0)
    buf_auto = org_rot.render(
        notes,
        timeline=tl,
        duration_beats=2.0,
        param_automation={
            "rotary_speed": AutomationLane.from_pairs([(0.0, 0.8), (2.0, 7.2)])
        },
    )
    _assert_canonical_clean(buf_auto, tl.beats_to_samples(2.0))
    assert float(np.mean(np.abs(buf_auto.data - buf_slow.data))) > 0.005


# ---------------------------------------------------------------------------
# 5. 5-point instrument contract, Session integration, caching, determinism, safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,auto_param,auto_vals",
    [
        (
            lambda: SubtractiveSynth.from_preset("analog_bass"),
            "cutoff",
            (300.0, 6000.0),
        ),
        (lambda: FMSynth.from_preset("epiano"), "mod_index", (0.2, 4.5)),
        (lambda: DrawbarOrgan.from_preset("jazz_888"), "rotary_speed", (0.7, 6.5)),
    ],
)
def test_five_point_instrument_contract(
    factory, auto_param: str, auto_vals: tuple[float, float]
) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.5, velocity=100),
    ]
    inst = factory()
    assert isinstance(inst, Synth)

    # 1. parameter_defaults
    defaults = inst.parameter_defaults()
    assert isinstance(defaults, dict)
    assert len(defaults) >= 5
    assert auto_param in defaults

    # 2. cc_events (CC11 expression swell + CC64 sustain)
    buf_cc = inst.render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[
            CCEvent(controller=11, value=25, beat=0.0),
            CCEvent(controller=11, value=127, beat=0.75),
            CCEvent(controller=64, value=127, beat=0.0),
            CCEvent(controller=64, value=0, beat=0.85),
        ],
    )
    _assert_canonical_clean(buf_cc, tl.beats_to_samples(1.0))

    # 3. pitch_bends
    buf_pb = inst.render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        pitch_bends=[
            PitchBendEvent(beat=0.0, semitones=0.0),
            PitchBendEvent(beat=0.5, semitones=2.0),
        ],
    )
    _assert_canonical_clean(buf_pb, tl.beats_to_samples(1.0))

    # 4. tuning (microtonal TuningSystem)
    tuning = TuningSystem.preset("just_intonation")
    buf_tun = inst.render(notes, timeline=tl, duration_beats=1.0, tuning=tuning)
    _assert_canonical_clean(buf_tun, tl.beats_to_samples(1.0))

    # 5. param_automation
    lane = AutomationLane.from_pairs([(0.0, auto_vals[0]), (1.0, auto_vals[1])])
    buf_auto = inst.render(
        notes, timeline=tl, duration_beats=1.0, param_automation={auto_param: lane}
    )
    _assert_canonical_clean(buf_auto, tl.beats_to_samples(1.0))


def test_compile_time_topology_cache_reuses_compiled_dsp_on_slider_changes() -> None:
    clear_faust_compile_cache()
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100)]

    s1 = SubtractiveSynth(
        osc1_waveform="saw", filter_mode="lp24", cutoff=600.0, resonance=0.2
    )
    s2 = SubtractiveSynth(
        osc1_waveform="saw", filter_mode="lp24", cutoff=4200.0, resonance=0.6
    )
    assert s1.topology_key == s2.topology_key
    assert s1.dsp_code == s2.dsp_code

    b1 = s1.render(notes, timeline=tl, duration_beats=1.0)
    stats_after_first = faust_compile_cache_stats()
    b2 = s2.render(notes, timeline=tl, duration_beats=1.0)
    stats_after_second = faust_compile_cache_stats()

    # Second render with different slider values must hit the compile cache with zero new misses
    assert stats_after_second["misses"] == stats_after_first["misses"]
    assert stats_after_second["hits"] > stats_after_first["hits"]
    # And still produce different audio because cutoff/resonance changed
    assert _spectral_centroid_hz(b2.data) > _spectral_centroid_hz(b1.data) * 1.5


def test_determinism_across_repeated_renders() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.4, velocity=100),
        NoteEvent(pitch=55, start_beat=0.1, duration_beats=0.4, velocity=110),
    ]
    for inst in (
        SubtractiveSynth.from_preset("detuned_lead"),
        FMSynth.from_preset("metallic_bell"),
        DrawbarOrgan.from_preset("gospel_full"),
    ):
        r1 = inst.render(notes, timeline=tl, duration_beats=0.5)
        r2 = inst.render(notes, timeline=tl, duration_beats=0.5)
        assert np.array_equal(r1.data, r2.data), (
            f"Non-deterministic output for {type(inst).__name__}"
        )


def test_extreme_resonance_and_feedback_clamped_safely() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=96, start_beat=0.0, duration_beats=0.5, velocity=127)]

    for mode in ("lp12", "lp24", "hp12", "bp12"):
        sub = SubtractiveSynth(
            filter_mode=mode, cutoff=18000.0, resonance=5.0, drive=10.0
        )
        buf = sub.render(notes, timeline=tl, duration_beats=0.5)
        assert np.all(np.isfinite(buf.data))

    fm = FMSynth(algorithm=1, feedback=10.0, mod_index=20.0)
    buf_fm = fm.render(notes, timeline=tl, duration_beats=0.5)
    assert np.all(np.isfinite(buf_fm.data))


def test_session_integration_and_instrument_catalog(tmp_path: Path) -> None:
    cat = instrument_catalog()
    for name in ("SubtractiveSynth", "FMSynth", "DrawbarOrgan"):
        assert name in cat
        assert cat[name]["engine"] == "faust"
        assert len(cat[name]["presets"]) >= 5

    sess = Session(bpm=120.0, bars=1, title="param_synths_session")
    sess.add_track(
        "bass",
        instrument=SubtractiveSynth.from_preset("analog_bass"),
        pattern=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=2.0, velocity=110)],
    )
    sess.add_track(
        "ep",
        instrument=FMSynth.from_preset("epiano"),
        pattern=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=95)],
    )
    sess.add_track(
        "organ",
        instrument=DrawbarOrgan.from_preset("jazz_888"),
        pattern=[NoteEvent(pitch=67, start_beat=1.0, duration_beats=2.0, velocity=90)],
    )
    bundle = sess.render(tmp_path / "out", target_lufs=-14.0)
    assert np.all(np.isfinite(bundle.mix.data))
    assert bundle.mix.peak_dbfs() > -30.0


# ---------------------------------------------------------------------------
# 6. SubtractiveSynth fidelity regressions: aliasing, DC offset, zippering, LFO slew
# ---------------------------------------------------------------------------


def _aliasing_dbc(audio: np.ndarray, f0_hz: float, sr: int = SAMPLE_RATE) -> float:
    """Measure strongest non-harmonic peak (in dBc relative to f0) in the steady-state middle."""
    mono = np.mean(audio, axis=0).astype(np.float64)
    seg = mono[int(mono.size * 0.15) : int(mono.size * 0.85)]
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    fund_mask = np.abs(freqs - f0_hz) < 35.0
    fund_peak = float(np.max(spec[fund_mask]))
    non_harm = freqs > 40.0
    for k in range(1, int((sr / 2.0) / f0_hz) + 1):
        non_harm &= np.abs(freqs - k * f0_hz) > 40.0
    alias_peak = float(np.max(spec[non_harm]))
    return float(20.0 * np.log10(max(alias_peak, 1e-12) / max(fund_peak, 1e-12)))


def test_subtractive_default_oversampling_and_explicit_overrides() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    default_synth = SubtractiveSynth()
    assert default_synth.oversample == 4
    assert SubtractiveSynth.from_preset("analog_bass").oversample == 4

    for os_factor in (1, 2, 4):
        explicit_synth = SubtractiveSynth(oversample=os_factor)
        assert explicit_synth.oversample == os_factor
        buf_init = explicit_synth.render(notes, timeline=tl, duration_beats=0.5)
        _assert_canonical_clean(buf_init, tl.beats_to_samples(0.5))

        buf_override = default_synth.render(
            notes, timeline=tl, duration_beats=0.5, oversample=os_factor
        )
        _assert_canonical_clean(buf_override, tl.beats_to_samples(0.5))


@pytest.mark.parametrize("waveform", ("saw", "square", "pwm"))
def test_subtractive_high_register_driven_aliasing_below_minus_62_dbc(
    waveform: str,
) -> None:
    tl = Timeline(bpm=120.0)
    # D#7 (MIDI 99, ~2489.02 Hz) at drive=4.0 with default SubtractiveSynth settings
    midi_pitch = 99
    f0_hz = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
    synth = SubtractiveSynth(
        osc1_waveform=waveform,
        osc1_level=1.0,
        osc1_pw=0.25,
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=16000.0,
        resonance=0.0,
        filter_env_amount=0.0,
        filter_keytrack=0.0,
        drive=4.0,
        amp_attack=0.005,
        amp_sustain=1.0,
    )
    buf = synth.render(
        [NoteEvent(pitch=midi_pitch, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.0,
    )
    _assert_canonical_clean(buf, tl.beats_to_samples(1.0))
    aliasing_dbc = _aliasing_dbc(buf.data, f0_hz)
    assert aliasing_dbc <= -62.0, (
        f"{waveform} D#7 drive=4.0 aliasing {aliasing_dbc:.2f} dBc > -62 dBc"
    )


@pytest.mark.parametrize(
    "waveform,pitch,drive",
    [
        ("pwm", 60, 1.0),  # C4 PWM pw=0.25
        ("pwm", 99, 4.0),  # D#7 PWM pw=0.25 driven
        ("saw", 60, 4.0),  # C4 driven saw
    ],
)
def test_subtractive_dc_blocker_removes_pwm_and_driven_offset(
    waveform: str,
    pitch: int,
    drive: float,
) -> None:
    tl = Timeline(bpm=120.0)
    synth = SubtractiveSynth(
        osc1_waveform=waveform,
        osc1_level=1.0,
        osc1_pw=0.25,
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=16000.0,
        resonance=0.0,
        filter_env_amount=0.0,
        filter_keytrack=0.0,
        drive=drive,
        amp_attack=0.005,
        amp_sustain=1.0,
    )
    buf = synth.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.2, velocity=110)],
        timeline=tl,
        duration_beats=1.2,
    )
    _assert_canonical_clean(buf, tl.beats_to_samples(1.2))
    steady = buf.data[:, int(0.2 * SAMPLE_RATE) : int(0.55 * SAMPLE_RATE)]
    dc_offset = float(np.max(np.abs(np.mean(steady, axis=1))))
    assert dc_offset < 0.005, f"Steady-state DC offset {dc_offset:.5f} >= 0.005"


@pytest.mark.parametrize("oversample", (1, 4))
def test_subtractive_cutoff_sweep_has_no_block_boundary_zippering(
    oversample: int,
) -> None:
    tl = Timeline(bpm=120.0)
    synth = SubtractiveSynth(
        osc1_waveform="saw",
        osc1_level=1.0,
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=200.0,
        resonance=0.75,
        filter_env_amount=0.0,
        filter_keytrack=0.0,
        amp_attack=0.005,
        amp_sustain=1.0,
        oversample=oversample,
    )
    lane = AutomationLane.from_pairs([(0.0, 200.0), (2.0, 6000.0)])
    buf = synth.render(
        [NoteEvent(pitch=48, start_beat=0.0, duration_beats=2.0, velocity=110)],
        timeline=tl,
        duration_beats=2.0,
        param_automation={"cutoff": lane},
    )
    _assert_canonical_clean(buf, tl.beats_to_samples(2.0))

    mono = np.mean(buf.data, axis=0).astype(np.float64)
    d2 = np.abs(np.diff(mono, n=2))
    idx = np.arange(d2.size) + 1
    block = Synth.AUTOMATION_BLOCK_SIZE
    valid = (idx >= block) & (idx < mono.size - block)
    near_boundary = valid & ((idx % block <= 2) | (idx % block >= block - 2))
    interior = valid & (~near_boundary)
    ratio = float(np.mean(d2[near_boundary]) / max(float(np.mean(d2[interior])), 1e-12))
    assert ratio < 1.2, (
        f"512-sample boundary zipper ratio {ratio:.3f}x >= 1.2x (oversample={oversample})"
    )


def test_subtractive_square_lfo_cutoff_modulation_click_free() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=110)]

    ref_synth = SubtractiveSynth(
        osc1_waveform="saw",
        osc1_level=1.0,
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=4000.0,
        resonance=0.6,
        filter_env_amount=0.0,
        filter_keytrack=0.0,
        amp_attack=0.005,
        amp_sustain=1.0,
    )
    lfo_synth = SubtractiveSynth(
        osc1_waveform="saw",
        osc1_level=1.0,
        osc2_level=0.0,
        sub_level=0.0,
        cutoff=1000.0,
        resonance=0.6,
        filter_env_amount=0.0,
        filter_keytrack=0.0,
        lfo1_waveform="square",
        lfo1_rate=4.0,
        mod_routes=[SynthModRoute("lfo1", "cutoff", 0.5)],
        amp_attack=0.005,
        amp_sustain=1.0,
    )

    ref_buf = ref_synth.render(notes, timeline=tl, duration_beats=1.0)
    lfo_buf = lfo_synth.render(notes, timeline=tl, duration_beats=1.0)
    _assert_canonical_clean(lfo_buf, tl.beats_to_samples(1.0))

    start_i = int(0.05 * SAMPLE_RATE)
    end_i = int(0.45 * SAMPLE_RATE)
    ref_seg = np.mean(ref_buf.data, axis=0)[start_i:end_i].astype(np.float64)
    lfo_seg = np.mean(lfo_buf.data, axis=0)[start_i:end_i].astype(np.float64)

    ref_max_slew = float(np.max(np.abs(np.diff(ref_seg))))
    lfo_max_slew = float(np.max(np.abs(np.diff(lfo_seg))))
    lfo_peak = float(np.max(np.abs(lfo_seg)))

    assert lfo_max_slew < lfo_peak, (
        f"Single-sample jump {lfo_max_slew:.4f} exceeds signal peak {lfo_peak:.4f}"
    )
    assert lfo_max_slew <= ref_max_slew * 1.35, (
        f"Square LFO slew {lfo_max_slew:.4f} exceeds normal audio slew {ref_max_slew:.4f}"
    )
