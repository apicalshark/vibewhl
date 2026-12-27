"""Tests for Circus Rave / Happy Hardcore / Denpa 185 BPM DSP, SFX, FX, and Mastering."""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationLane,
    FXChain,
    NoteEvent,
    SFZInstrument,
    Synth,
    Timeline,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.assets import get_starter_sfz
from vibewhl.instruments import (
    FOLEY_PRESETS,
    quiz_wrong,
    render_foley,
    slide_whistle,
    synth_hardcore_kick,
)
from vibewhl.instruments.drum_kit import render_drum_preset

NEW_SYNTH_PRESETS = [
    "hyper_supersaw",
    "pulse_lead",
    "formant_saw_lead",
    "rave_piano",
    "overdrive_guitar",
    "chiptune_arp",
    "eerie_music_box",
    "calliope",
    "dissonant_dark_pad",
    "grit_saw_bass",
    "staccato_pluck_bass",
    "screaming_lead",
]


def test_hardcore_drum_presets_are_tight_and_punchy() -> None:
    kick = render_drum_preset("b-kick-hardcore")
    snare = render_drum_preset("b-snare-hardcore")
    ohat = render_drum_preset("b-openhat-rave")

    for buf in (kick, snare, ohat):
        assert buf.shape[0] == 2
        assert buf.data.dtype == np.float32
        assert buf.peak_dbfs() > -3.0

    # 185 BPM beat is 0.324s; hardcore kick should stay tight (< 0.30s)
    assert kick.duration_seconds < 0.30
    custom_kick = synth_hardcore_kick(decay=0.18, click_hz=4200.0)
    assert custom_kick.peak_dbfs() > -3.0


@pytest.mark.parametrize("preset", NEW_SYNTH_PRESETS)
def test_new_rave_and_circus_synths_render_cleanly(preset: str) -> None:
    tl = Timeline(bpm=185.0)
    pitch = 86 if preset == "screaming_lead" else (45 if "bass" in preset else 69)
    notes = [
        NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=pitch + 3, start_beat=0.5, duration_beats=0.5, velocity=115),
    ]
    synth = Synth(preset)
    buf = synth.render(notes, timeline=tl, duration_beats=2.0)
    assert buf.shape == (2, tl.beats_to_samples(2.0))
    assert buf.rms_dbfs() > -45.0
    assert buf.peak_dbfs() <= 0.5


def test_hyper_supersaw_portamento_glide() -> None:
    tl = Timeline(bpm=185.0)
    notes = [
        NoteEvent(pitch=62, start_beat=0.0, duration_beats=0.75, velocity=115),
        NoteEvent(pitch=74, start_beat=0.75, duration_beats=0.75, velocity=115),
    ]
    synth = Synth(
        "hyper_supersaw", params={"glide": 0.035, "detune": 0.02}, num_voices=1
    )
    buf = synth.render(notes, timeline=tl, duration_beats=2.0)
    assert buf.rms_dbfs() > -30.0


def test_sfz_release_override_cuts_tail() -> None:
    tl = Timeline(bpm=185.0)
    piano = SFZInstrument(get_starter_sfz("piano"))
    notes = [NoteEvent(pitch=62, start_beat=0.0, duration_beats=0.25, velocity=110)]
    normal = piano.render(notes, timeline=tl, duration_beats=2.0)
    cut = piano.render(notes, timeline=tl, duration_beats=2.0, release_override=0.006)
    tail_start = tl.beats_to_samples(0.5)
    normal_tail_rms = float(np.sqrt(np.mean(normal.data[:, tail_start:] ** 2)))
    cut_tail_rms = float(np.sqrt(np.mean(cut.data[:, tail_start:] ** 2)))
    assert cut_tail_rms < normal_tail_rms * 0.25


@pytest.mark.parametrize("kind", sorted(FOLEY_PRESETS))
def test_all_foley_and_sfx_presets(kind: str) -> None:
    buf = render_foley(kind)
    assert buf.shape[0] == 2
    assert buf.num_samples > 0
    assert buf.rms_dbfs() > -45.0
    assert buf.peak_dbfs() <= 0.1


def test_foley_variants() -> None:
    for direction in ("up", "down", "up_down"):
        w = slide_whistle(0.4, direction=direction)
        assert w.rms_dbfs() > -30.0
    for mode in ("buzzer", "siren"):
        q = quiz_wrong(0.5, mode=mode)
        assert q.rms_dbfs() > -25.0


def _spectral_centroid_hz(mono: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(mono.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / SAMPLE_RATE)
    total = float(np.sum(spec))
    return float(np.sum(freqs * spec) / total) if total > 1e-12 else 0.0


def test_foley_rbj_sweeps_direction_determinism_and_edge_cases() -> None:
    from scipy import signal

    from vibewhl.instruments.foley import (
        _sweep_bandpass_noise,
        metal_friction_riser,
        white_noise_downlifter,
        white_noise_riser,
    )

    # 1. Finite, deterministic stereo output and short-duration safety
    for fn in (metal_friction_riser, white_noise_riser, white_noise_downlifter):
        buf_a = fn(duration_seconds=1.2)
        buf_b = fn(duration_seconds=1.2)
        assert buf_a.shape[0] == 2
        assert buf_a.data.dtype == np.float32
        assert np.all(np.isfinite(buf_a.data))
        assert np.array_equal(buf_a.data, buf_b.data)
        assert buf_a.rms_dbfs() > -45.0
        assert buf_a.peak_dbfs() <= 0.1

        for short_dur in (0.01, 0.05):
            short_buf = fn(duration_seconds=short_dur)
            assert short_buf.shape[0] == 2
            assert short_buf.num_samples > 0
            assert np.all(np.isfinite(short_buf.data))

    # 2. Spectral centroid sweep direction (early vs late window)
    for fn, expect_rising in (
        (white_noise_riser, True),
        (metal_friction_riser, True),
        (white_noise_downlifter, False),
    ):
        buf = fn(duration_seconds=2.0)
        mono = 0.5 * (buf.data[0] + buf.data[1])
        n = len(mono)
        early = mono[int(0.15 * n) : int(0.35 * n)]
        late = mono[int(0.65 * n) : int(0.85 * n)]
        c_early = _spectral_centroid_hz(early)
        c_late = _spectral_centroid_hz(late)
        if expect_rising:
            assert c_late > c_early, (
                f"{fn.__name__}: expected rising centroid ({c_early:.1f} -> {c_late:.1f} Hz)"
            )
        else:
            assert c_late < c_early, (
                f"{fn.__name__}: expected falling centroid ({c_early:.1f} -> {c_late:.1f} Hz)"
            )

    # 3. Non-shrill 3-10 kHz energy ceiling on metal_friction_riser
    mfr = metal_friction_riser(duration_seconds=1.0)
    mono_mfr = 0.5 * (mfr.data[0] + mfr.data[1])
    f, pxx = signal.welch(mono_mfr, fs=SAMPLE_RATE, nperseg=min(4096, len(mono_mfr)))
    tot = float(np.trapezoid(pxx, f)) + 1e-18
    shrill = float(
        np.trapezoid(pxx[(f >= 3000) & (f <= 10000)], f[(f >= 3000) & (f <= 10000)])
    )
    assert (shrill / tot) < 0.20, (
        f"metal_friction_riser 3-10kHz energy too high: {shrill / tot:.2%}"
    )

    # 4. Direct edge cases on _sweep_bandpass_noise
    empty = _sweep_bandpass_noise(np.empty((2, 0), dtype=np.float64), 200.0, 2000.0)
    assert empty.shape == (2, 0)
    assert empty.dtype == np.float64

    rng = np.random.default_rng(7)
    nz = rng.uniform(-1.0, 1.0, size=(2, 2048))
    for f0, f1 in ((0.0, 1200.0), (-50.0, 800.0), (500.0, 0.0), (-20.0, -10.0)):
        out = _sweep_bandpass_noise(nz, f0, f1, q=1.5)
        assert out.shape == (2, 2048)
        assert np.all(np.isfinite(out))

    # Backward-compatible hop parameter is accepted (deprecated) and ignored
    from vibewhl.core.errors import VibewhlDeprecationWarning

    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        out_h1 = _sweep_bandpass_noise(nz, 240.0, 4800.0, q=1.2, hop=128)
    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        out_h2 = _sweep_bandpass_noise(nz, 240.0, 4800.0, q=1.2, hop=1024)
    assert np.array_equal(out_h1, out_h2)


def test_foley_rbj_sweep_warm_performance() -> None:
    import time

    from vibewhl.instruments.foley import metal_friction_riser, white_noise_riser

    # Warm up lazy Numba kernel compilation
    white_noise_riser(duration_seconds=0.05)

    t0 = time.perf_counter()
    riser = white_noise_riser(duration_seconds=4.0)
    t_riser = time.perf_counter() - t0

    t1 = time.perf_counter()
    metal = metal_friction_riser(duration_seconds=4.0)
    t_metal = time.perf_counter() - t1

    assert riser.num_samples == round(4.0 * SAMPLE_RATE)
    assert metal.num_samples == round(4.0 * SAMPLE_RATE)
    # Previous SciPy per-hop loop took ~460 ms (white_noise_riser) and ~2650 ms (metal_friction_riser).
    assert t_riser < 0.5, f"white_noise_riser(4.0s) warm took {t_riser * 1000:.1f} ms"
    assert t_metal < 1.2, (
        f"metal_friction_riser(4.0s) warm took {t_metal * 1000:.1f} ms"
    )


def test_time_varying_fx_auto_pan_tape_stop_glitch_gate_and_filter() -> None:
    tl = Timeline(bpm=185.0)
    n = tl.bars_to_samples(2.0)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Rich broadband tone (100Hz + 1000Hz + 6000Hz)
    sig = (
        0.35 * np.sin(2.0 * np.pi * 100.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 6000.0 * t)
    ).astype(np.float32)
    src = AudioBuffer(np.vstack([sig, sig]))

    # 1. Auto-pan creates clear L/R stereo difference
    panned = FXChain().auto_pan(bpm=185.0, note="2n", depth=0.95).process(src)
    assert float(np.mean(np.abs(panned.data[0] - panned.data[1]))) > 0.05

    # 2. Tape stop + mute_after silences audio after stop window
    stopped = (
        FXChain()
        .tape_stop(start_beat=2.0, duration_beats=2.0, timeline=tl, mute_after=True)
        .process(src)
    )
    after_idx = tl.beats_to_samples(4.1)
    assert float(np.max(np.abs(stopped.data[:, after_idx:]))) == 0.0

    # 3. Stutter glitch alters only its target beat window
    glitched = (
        FXChain()
        .stutter_glitch(
            start_beat=4.0,
            duration_beats=4.0,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
        )
        .process(src)
    )
    w0 = tl.beats_to_samples(4.0)
    assert np.allclose(glitched.data[:, :w0], src.data[:, :w0])
    assert not np.allclose(glitched.data[:, w0:], src.data[:, w0:])

    # 4. Trance gate creates rhythmic silence pockets
    gated = (
        FXChain().trance_gate(bpm=185.0, note="16n", duty=0.45, depth=1.0).process(src)
    )
    assert gated.rms_dbfs() < src.rms_dbfs() - 1.5

    # 5. Automated HPF sweep 20Hz -> 2000Hz attenuates 100Hz tone at the end
    low_tone = AudioBuffer(
        np.vstack(
            [
                0.6 * np.sin(2.0 * np.pi * 80.0 * t),
                0.6 * np.sin(2.0 * np.pi * 80.0 * t),
            ]
        ).astype(np.float32)
    )
    hpf_lane = AutomationLane.from_pairs(
        [(0.0, 20.0), (4.0, 20.0), (8.0, 2000.0)], curve="linear"
    )
    swept_hp = (
        FXChain()
        .automated_filter(mode="highpass", cutoff_lane=hpf_lane, timeline=tl)
        .process(low_tone)
    )
    early_rms = float(
        np.sqrt(np.mean(swept_hp.data[:, : tl.beats_to_samples(3.0)] ** 2))
    )
    late_rms = float(
        np.sqrt(np.mean(swept_hp.data[:, tl.beats_to_samples(7.0) :] ** 2))
    )
    assert late_rms < early_rms * 0.2

    # 6. Automated BPF narrow-radio (600-2200Hz) -> full (20-20000Hz)
    lo_lane = AutomationLane.from_pairs([(0.0, 600.0), (8.0, 20.0)], curve="linear")
    hi_lane = AutomationLane.from_pairs([(0.0, 2200.0), (8.0, 20000.0)], curve="linear")
    swept_bp = (
        FXChain()
        .automated_filter(
            mode="bandpass", cutoff_lane=lo_lane, high_cutoff_lane=hi_lane, timeline=tl
        )
        .process(low_tone)
    )
    bp_early = float(
        np.sqrt(np.mean(swept_bp.data[:, : tl.beats_to_samples(1.0)] ** 2))
    )
    bp_late = float(np.sqrt(np.mean(swept_bp.data[:, tl.beats_to_samples(7.0) :] ** 2)))
    assert bp_late > bp_early * 2.5

    # 7. Windowed FX only affects inside [start_beat, end_beat)
    win_sat = (
        FXChain()
        .windowed(
            start_beat=4.0,
            end_beat=8.0,
            timeline=tl,
            fn=FXChain().saturate(drive_db=14.0, mix=0.8),
        )
        .process(src)
    )
    assert np.allclose(
        win_sat.data[:, : tl.beats_to_samples(3.8)],
        src.data[:, : tl.beats_to_samples(3.8)],
    )
    assert not np.allclose(
        win_sat.data[:, tl.beats_to_samples(4.5) :],
        src.data[:, tl.beats_to_samples(4.5) :],
    )


def test_hard_cut_and_hyper_loud_mastering() -> None:
    tl = Timeline(bpm=185.0)
    # 4 bars of loud dense rave synth + kick, then hard cut at Bar 3 Beat 1 (beat 8.0)
    synth = Synth("hyper_supersaw")
    notes = [
        NoteEvent(pitch=p, start_beat=b, duration_beats=0.9, velocity=115)
        for b in range(12)
        for p in (62, 65, 69, 74)
    ]
    raw = synth.render(notes, timeline=tl, duration_beats=16.0)
    cut_buf = FXChain().hard_cut(cut_beat=12.0, timeline=tl, fade_ms=15.0).process(raw)

    mastered = master_bus(cut_buf, target_lufs=-5.5, ceiling_dbtp=-1.0)
    meter = pyln.Meter(SAMPLE_RATE)
    lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
    tp = measure_true_peak_dbtp(mastered)

    assert abs(lufs - (-5.5)) <= 0.25, f"Expected ~ -5.5 LUFS, got {lufs:.2f}"
    assert tp <= -1.0, f"Expected <= -1.0 dBTP, got {tp:.2f}"

    # Verify absolute silence within 50ms after cut_beat (beat 12.0)
    silence_check_idx = tl.beats_to_samples(12.0) + round(0.05 * SAMPLE_RATE)
    post_cut_peak = float(np.max(np.abs(mastered.data[:, silence_check_idx:])))
    assert post_cut_peak < 1e-6, (
        f"Expected silence after hard_cut, got peak={post_cut_peak}"
    )


def test_hyper_loud_mastering_does_not_duck_hf_cymbal_climax() -> None:
    """Regression test: ultrasonic LPF prevents tanh/cymbal ISP ducking on dense HF climaxes."""
    tl = Timeline(bpm=185.0)
    # 2 bars normal supersaw, followed by 2 bars supersaw + loud bright crash/ride cymbal wall
    synth = Synth("hyper_supersaw")
    notes = [
        NoteEvent(pitch=p, start_beat=b, duration_beats=0.9, velocity=115)
        for b in range(16)
        for p in (62, 65, 69, 74)
    ]
    base = synth.render(notes, timeline=tl, duration_beats=16.0)
    crash = render_drum_preset("b-crash")
    climax = base
    for b in range(8, 16, 2):
        climax = climax.mix(
            crash, offset_samples=tl.beats_to_samples(b), gain_db=-4.0
        ).pad_or_trim(base.num_samples)

    mastered = master_bus(climax, target_lufs=-5.5, ceiling_dbtp=-1.0)
    tp = measure_true_peak_dbtp(mastered)
    assert tp <= -1.0

    mid = tl.beats_to_samples(8.0)
    first_half = AudioBuffer(mastered.data[:, :mid])
    second_half = AudioBuffer(mastered.data[:, mid:])
    # Climax (with cymbal wall) must not duck below the first half
    assert second_half.rms_dbfs() >= first_half.rms_dbfs() - 0.5
    # Inter-sample peak gap on dense HF climax should stay tight (< 1.5 dB)
    climax_tp = measure_true_peak_dbtp(second_half)
    assert (climax_tp - second_half.peak_dbfs()) < 1.5
