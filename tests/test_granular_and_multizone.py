"""Tests for GranularSynth, MultiZoneSampler, upgraded SampleInstrument/BeatSlicer, SFZ LFO/in-memory regions, and live multi-out DrumKit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    AutomationLane,
    AutomationPoint,
    BeatSlicer,
    CCEvent,
    DrumKit,
    FXChain,
    GranularSynth,
    MultiZoneSampler,
    NoteEvent,
    PitchBendEvent,
    SampleInstrument,
    SampleZone,
    Session,
    SFZInstrument,
    SFZRegion,
    Timeline,
    WavetableSynth,
    instrument_catalog,
    render_kicker,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


def _sine_buf(freq_hz: float, duration_s: float = 0.5, amp: float = 0.6) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _saw_buf(freq_hz: float, duration_s: float = 0.5, amp: float = 0.5) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    phase = (freq_hz * t) % 1.0
    wave = (amp * (2.0 * phase - 1.0)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _spectral_centroid(buf: AudioBuffer) -> float:
    mono = 0.5 * (buf.data[0] + buf.data[1])
    if mono.size < 16 or float(np.max(np.abs(mono))) < 1e-7:
        return 0.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / SAMPLE_RATE)
    total = float(np.sum(spec))
    return float(np.sum(freqs * spec) / total) if total > 1e-12 else 0.0


def _dominant_freq(buf: AudioBuffer) -> float:
    mono = 0.5 * (buf.data[0] + buf.data[1])
    if mono.size < 64:
        return 0.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / SAMPLE_RATE)
    return float(freqs[int(np.argmax(spec))])


# ------------------------------------------------------------------ GranularSynth


def test_granular_synth_determinism_and_parameters() -> None:
    # Two-part source: low 220 Hz in first half, high 1320 Hz in second half
    n_half = SAMPLE_RATE // 2
    t = np.arange(n_half, dtype=np.float32) / float(SAMPLE_RATE)
    lo = (0.6 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    hi = (0.6 * np.sin(2.0 * np.pi * 1320.0 * t)).astype(np.float32)
    wave = np.concatenate([lo, hi])
    source = AudioBuffer(np.vstack([wave, wave]))

    tl = Timeline(bpm=120.0)
    chord = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.5, velocity=95),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.5, velocity=90),
    ]

    g1 = GranularSynth(
        source,
        grain_ms=65,
        density=18,
        position=0.1,
        spray=0.05,
        stereo_spread=0.7,
        seed=123,
    )
    g2 = GranularSynth(
        source,
        grain_ms=65,
        density=18,
        position=0.1,
        spray=0.05,
        stereo_spread=0.7,
        seed=123,
    )
    out1 = g1.render(chord, timeline=tl, duration_beats=2.0)
    out2 = g2.render(chord, timeline=tl, duration_beats=2.0)

    assert out1.sample_rate == SAMPLE_RATE
    assert out1.num_samples == tl.beats_to_samples(2.0)
    assert out1.peak_dbfs() > -25.0
    # 100% deterministic for same seed
    assert np.array_equal(out1.data, out2.data)

    # Stereo spread produces non-identical L/R channels from a mono source
    lr_diff = float(np.mean(np.abs(out1.data[0] - out1.data[1])))
    assert lr_diff > 1e-3

    # Different scan position (first half 220 Hz vs second half 1320 Hz) yields much higher centroid
    single_note = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)
    ]
    g_lo = GranularSynth(source, grain_ms=60, density=20, position=0.05, seed=7)
    g_hi = GranularSynth(source, grain_ms=60, density=20, position=0.85, seed=7)
    buf_lo = g_lo.render(single_note, timeline=tl, duration_beats=1.0)
    buf_hi = g_hi.render(single_note, timeline=tl, duration_beats=1.0)
    assert _spectral_centroid(buf_hi) > _spectral_centroid(buf_lo) * 2.5

    # Changing grain_ms, density, and pitch transposition produces measurable changes
    buf_small_grain = GranularSynth(
        source, grain_ms=20, density=20, position=0.05, seed=7
    ).render(single_note, timeline=tl, duration_beats=1.0)
    buf_dense = GranularSynth(
        source, grain_ms=60, density=45, position=0.05, seed=7
    ).render(single_note, timeline=tl, duration_beats=1.0)
    buf_oct_up = g_lo.render(
        [NoteEvent(pitch=72, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.0,
    )
    assert float(np.mean(np.abs(buf_small_grain.data - buf_lo.data))) > 1e-3
    assert float(np.mean(np.abs(buf_dense.data - buf_lo.data))) > 1e-3
    assert _spectral_centroid(buf_oct_up) > _spectral_centroid(buf_lo) * 1.6


def test_granular_synth_windows_filter_automation_cc_pb_tuning() -> None:
    source = _saw_buf(220.0, duration_s=1.0)
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=100)]

    # All 3 window types render cleanly and differ
    outs = {}
    for wt in ("hann", "tukey", "gaussian"):
        gs = GranularSynth(source, grain_ms=50, density=20, window=wt, seed=11)  # type: ignore[arg-type]
        outs[wt] = gs.render(notes, timeline=tl, duration_beats=2.0)
        assert outs[wt].peak_dbfs() > -25.0
    assert float(np.mean(np.abs(outs["hann"].data - outs["tukey"].data))) > 1e-3
    assert float(np.mean(np.abs(outs["hann"].data - outs["gaussian"].data))) > 1e-3

    # Multi-mode filter attenuates brightness
    unfiltered = GranularSynth(source, grain_ms=50, density=20, seed=11).render(
        notes, timeline=tl, duration_beats=1.5
    )
    filtered = GranularSynth(
        source, grain_ms=50, density=20, cutoff_hz=500.0, resonance_db=4.0, seed=11
    ).render(notes, timeline=tl, duration_beats=1.5)
    assert _spectral_centroid(filtered) < _spectral_centroid(unfiltered) * 0.6

    # CC1 scan position modulation and param_automation
    n_half = SAMPLE_RATE // 2
    t = np.arange(n_half, dtype=np.float32) / float(SAMPLE_RATE)
    two_tone = np.concatenate(
        [0.5 * np.sin(2 * np.pi * 220 * t), 0.5 * np.sin(2 * np.pi * 1100 * t)]
    )
    two_buf = AudioBuffer(np.vstack([two_tone, two_tone]).astype(np.float32))
    gs_scan = GranularSynth(two_buf, grain_ms=50, density=22, seed=5)
    cc1_low = gs_scan.render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        cc_events=[CCEvent(controller=1, value=5, beat=0.0)],
    )
    cc1_high = gs_scan.render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        cc_events=[CCEvent(controller=1, value=120, beat=0.0)],
    )
    assert _spectral_centroid(cc1_high) > _spectral_centroid(cc1_low) * 2.0

    pos_lane = AutomationLane(
        points=[AutomationPoint(0.0, 0.05), AutomationPoint(1.5, 0.9)]
    )
    auto_out = gs_scan.render(
        notes, timeline=tl, duration_beats=1.5, param_automation={"position": pos_lane}
    )
    assert auto_out.peak_dbfs() > -25.0

    # Pitch bend + microtonal tuning (verified with pure 220 Hz sine for exact frequency tracking)
    sine_220 = _sine_buf(220.0, duration_s=1.0)
    base_sine = GranularSynth(sine_220, grain_ms=55, density=22, seed=5).render(
        notes, timeline=tl, duration_beats=1.5
    )
    pb_out = GranularSynth(sine_220, grain_ms=55, density=22, seed=5).render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        pitch_bends=[PitchBendEvent(beat=0.0, semitones=7.0)],
    )
    assert abs(_dominant_freq(base_sine) - 220.0) < 15.0
    assert abs(_dominant_freq(pb_out) - 220.0 * (2.0 ** (7.0 / 12.0))) < 20.0

    # Custom tuning (+12 semitones / octave up)
    def oct_tuning(midi: int) -> float:
        return 440.0 * (2.0 ** ((midi + 12 - 69) / 12.0))

    tuned_out = GranularSynth(sine_220, grain_ms=55, density=22, seed=5).render(
        notes, timeline=tl, duration_beats=1.5, tuning=oct_tuning
    )
    assert abs(_dominant_freq(tuned_out) - 440.0) < 20.0


# ------------------------------------------------------------------ MultiZoneSampler & SampleInstrument


def test_multizone_sampler_key_velocity_rr_and_click_free_loop() -> None:
    low_zone_buf = _sine_buf(200.0, duration_s=0.25)
    high_zone_buf = _sine_buf(800.0, duration_s=0.25)
    loud_zone_buf = _sine_buf(1600.0, duration_s=0.25)
    rr_a_buf = _sine_buf(330.0, duration_s=0.2)
    rr_b_buf = _sine_buf(660.0, duration_s=0.2)

    sampler = MultiZoneSampler(
        zones=[
            SampleZone(
                low_zone_buf, lokey=36, hikey=59, root_note=48, lovel=0, hivel=127
            ),
            SampleZone(
                high_zone_buf, lokey=60, hikey=84, root_note=60, lovel=0, hivel=80
            ),
            SampleZone(
                loud_zone_buf, lokey=60, hikey=84, root_note=60, lovel=81, hivel=127
            ),
            SampleZone(rr_a_buf, lokey=90, hikey=90, root_note=90, rr_group=1),
            SampleZone(rr_b_buf, lokey=90, hikey=90, root_note=90, rr_group=1),
        ],
        release_s=0.02,
    )
    tl = Timeline(bpm=120.0)

    # Key range routing
    out_lo = sampler.render(
        [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100)],
        timeline=tl,
    )
    out_hi_soft = sampler.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=60)],
        timeline=tl,
    )
    out_hi_loud = sampler.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=115)],
        timeline=tl,
    )

    assert abs(_dominant_freq(out_lo) - 200.0) < 15.0
    assert abs(_dominant_freq(out_hi_soft) - 800.0) < 20.0
    assert abs(_dominant_freq(out_hi_loud) - 1600.0) < 25.0

    # Round-robin cycling on repeated hits of pitch 90
    rr_notes = [
        NoteEvent(pitch=90, start_beat=0.0, duration_beats=0.4, velocity=100),
        NoteEvent(pitch=90, start_beat=0.5, duration_beats=0.4, velocity=100),
    ]
    rr_out = sampler.render(rr_notes, timeline=tl, duration_beats=1.0)
    half = tl.beats_to_samples(0.5)
    hit1 = AudioBuffer(rr_out.data[:, :half])
    hit2 = AudioBuffer(rr_out.data[:, half:])
    assert abs(_dominant_freq(hit1) - 330.0) < 20.0
    assert abs(_dominant_freq(hit2) - 660.0) < 25.0

    # Click-free equal-power loop crossfade discontinuity check:
    # Construct a buffer whose end (+0.8) and start (-0.8) have a huge step discontinuity (1.6)
    n_loop = 4800  # 100 ms
    ramp = np.linspace(-0.8, 0.8, n_loop, dtype=np.float32)
    step_buf = AudioBuffer(np.vstack([ramp, ramp]))
    loop_sampler = MultiZoneSampler(
        zones=[
            SampleZone(
                step_buf,
                lokey=60,
                hikey=60,
                root_note=60,
                loop=True,
                loop_crossfade_ms=15.0,
            )
        ],
        attack_s=0.001,
        release_s=0.01,
    )
    loop_out = loop_sampler.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_beats=1.0,
    )
    # Inspect interior samples (past attack, before release) for max sample-to-sample jump
    interior = loop_out.data[0, 500 : tl.beats_to_samples(0.9)]
    max_jump = float(np.max(np.abs(np.diff(interior))))
    # Hard np.tile would produce a ~1.6 click jump; equal-power crossfade stays smooth (< 0.05)
    assert max_jump < 0.05


def test_sample_instrument_upgrades_crossfade_filter_cc_pb_tuning() -> None:
    # Discontinuity check on SampleInstrument crossfaded loop
    ramp = np.linspace(-0.7, 0.7, 4800, dtype=np.float32)
    step_buf = AudioBuffer(np.vstack([ramp, ramp]))
    tl = Timeline(bpm=120.0)
    si_loop = SampleInstrument(
        step_buf, root_note=60, loop=True, loop_crossfade_ms=12.0, attack_s=0.001
    )
    looped = si_loop.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_beats=1.0,
    )
    interior = looped.data[0, 500 : tl.beats_to_samples(0.9)]
    assert float(np.max(np.abs(np.diff(interior)))) < 0.05

    # Filter + pitch bend + CC11 + tuning
    saw = _saw_buf(220.0, duration_s=1.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)]
    dry = SampleInstrument(saw, root_note=60).render(
        notes, timeline=tl, duration_beats=1.0
    )
    lpf = SampleInstrument(saw, root_note=60, cutoff_hz=500.0, resonance_db=3.0).render(
        notes, timeline=tl, duration_beats=1.0
    )
    assert _spectral_centroid(lpf) < _spectral_centroid(dry) * 0.6

    quiet_cc11 = SampleInstrument(saw, root_note=60).render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=11, value=32, beat=0.0)],
    )
    assert quiet_cc11.rms_dbfs() < dry.rms_dbfs() - 6.0

    sine_220 = _sine_buf(220.0, duration_s=1.0)
    bent = SampleInstrument(sine_220, root_note=60).render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        pitch_bends=[PitchBendEvent(beat=0.0, semitones=5.0)],
    )
    assert abs(_dominant_freq(bent) - 220.0 * (2.0 ** (5.0 / 12.0))) < 15.0

    def fifth_up_tuning(midi: int) -> float:
        return 440.0 * (2.0 ** ((midi + 7 - 69) / 12.0))

    tuned = SampleInstrument(sine_220, root_note=60).render(
        notes, timeline=tl, duration_beats=1.0, tuning=fifth_up_tuning
    )
    assert abs(_dominant_freq(tuned) - 220.0 * (2.0 ** (7.0 / 12.0))) < 15.0


# ------------------------------------------------------------------ BeatSlicer upgrades


def test_beat_slicer_one_shot_choke_and_slice_fx() -> None:
    # 2-second buffer sliced into 4 slices of 0.5 s each (24,000 samples per slice)
    src = _saw_buf(440.0, duration_s=2.0)
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5 s

    # Short trigger note (0.1 beat = 50 ms)
    short_note = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.1, velocity=110)]

    slicer_gated = BeatSlicer(src, num_slices=4, base_note=48, one_shot=False)
    gated_out = slicer_gated.render(short_note, timeline=tl, duration_beats=1.0)
    # Past 0.2 s (9600 samples), gated mode is silent
    assert float(np.max(np.abs(gated_out.data[:, 10000:20000]))) < 1e-6

    slicer_oneshot = BeatSlicer(src, num_slices=4, base_note=48, one_shot=True)
    oneshot_out = slicer_oneshot.render(short_note, timeline=tl, duration_beats=1.0)
    # In one-shot mode, full 0.5 s slice rings through samples 10000..20000
    assert float(np.max(np.abs(oneshot_out.data[:, 10000:20000]))) > 0.1

    # Choke group: note 49 chokes note 48 at beat 0.25 (sample 6000)
    slicer_oneshot.set_choke_group(49, [48])
    choke_notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.1, velocity=110),
        NoteEvent(
            pitch=49, start_beat=0.25, duration_beats=0.02, velocity=1
        ),  # tiny trigger
    ]
    # Use silent slice 1 so we measure only choked slice 0 tail
    slicer_oneshot.slices[1] = AudioBuffer.silence(100)
    choked_out = slicer_oneshot.render(choke_notes, timeline=tl, duration_beats=1.0)
    # Past beat 0.25 + 10ms fade (~6500 samples), slice 0 must be completely silenced
    assert float(np.max(np.abs(choked_out.data[:, 8000:20000]))) < 1e-5

    # Per-slice FXChain
    slicer_fx = BeatSlicer(src, num_slices=4, base_note=48, one_shot=True)
    slicer_fx.set_slice_fx(0, FXChain().lowpass(400.0))
    fx_out = slicer_fx.render(short_note, timeline=tl, duration_beats=1.0)
    assert _spectral_centroid(fx_out) < _spectral_centroid(oneshot_out) * 0.6


# ------------------------------------------------------------------ SFZInstrument.from_regions & LFOs


def test_sfz_from_regions_and_lfo_opcodes() -> None:
    saw = _saw_buf(220.0, duration_s=1.2)
    sine = _sine_buf(440.0, duration_s=1.2)
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=110)]

    # Programmatic in-memory SFZInstrument without any disk files
    base_inst = SFZInstrument.from_regions(
        [
            {
                "sample": "saw_c4",
                "lokey": 48,
                "hikey": 72,
                "pitch_keycenter": 60,
                "cutoff": 2000.0,
            },
        ],
        sample_buffers={"saw_c4": saw},
    )
    base_out = base_inst.render(note, timeline=tl, duration_beats=2.0, tail_seconds=0.0)
    assert base_out.peak_dbfs() > -20.0

    # Amplitude LFO (tremolo)
    amp_lfo_inst = SFZInstrument.from_regions(
        [
            SFZRegion(
                sample=Path("sine_c4"),
                lokey=0,
                hikey=127,
                pitch_keycenter=60,
                amplfo_freq=4.0,
                amplfo_depth=12.0,
            )
        ],
        sample_buffers={"sine_c4": sine},
    )
    amp_out = amp_lfo_inst.render(
        note, timeline=tl, duration_beats=2.0, tail_seconds=0.0
    )
    # Quarter-cycle peaks (t=1/16s -> +12 dB) vs troughs (t=3/16s -> -12 dB) at 4 Hz
    q_peak = amp_out.data[0, round(0.04 * SAMPLE_RATE) : round(0.08 * SAMPLE_RATE)]
    q_trough = amp_out.data[0, round(0.17 * SAMPLE_RATE) : round(0.21 * SAMPLE_RATE)]
    rms_peak = float(np.sqrt(np.mean(q_peak**2)))
    rms_trough = float(np.sqrt(np.mean(q_trough**2)))
    assert rms_peak > rms_trough * 3.0

    # Pitch LFO (vibrato)
    pitch_lfo_inst = SFZInstrument.from_regions(
        [
            {
                "sample": "sine_c4",
                "lokey": 0,
                "hikey": 127,
                "pitch_keycenter": 60,
                "pitchlfo_freq": 5.0,
                "pitchlfo_depth": 200.0,  # ±2 semitones
            }
        ],
        sample_buffers={"sine_c4": sine},
    )
    sine_dry = SFZInstrument.from_regions(
        [{"sample": "sine_c4", "lokey": 0, "hikey": 127, "pitch_keycenter": 60}],
        sample_buffers={"sine_c4": sine},
    ).render(note, timeline=tl, duration_beats=2.0, tail_seconds=0.0)
    pitch_out = pitch_lfo_inst.render(
        note, timeline=tl, duration_beats=2.0, tail_seconds=0.0
    )
    assert float(np.mean(np.abs(pitch_out.data - sine_dry.data))) > 0.05

    # Filter LFO (wobble)
    fil_lfo_inst = SFZInstrument.from_regions(
        [
            {
                "sample": "saw_c4",
                "lokey": 0,
                "hikey": 127,
                "pitch_keycenter": 60,
                "cutoff": 1200.0,
                "fillfo_freq": 2.0,
                "fillfo_depth": 2400.0,  # ±2 octaves
            }
        ],
        sample_buffers={"saw_c4": saw},
    )
    fil_out = fil_lfo_inst.render(
        note, timeline=tl, duration_beats=2.0, tail_seconds=0.0
    )
    # At 2 Hz: 0.05..0.20 s is positive half-cycle (bright), 0.30..0.45 s is negative half-cycle (dark)
    bright_seg = AudioBuffer(
        fil_out.data[:, round(0.05 * SAMPLE_RATE) : round(0.20 * SAMPLE_RATE)]
    )
    dark_seg = AudioBuffer(
        fil_out.data[:, round(0.30 * SAMPLE_RATE) : round(0.45 * SAMPLE_RATE)]
    )
    assert _spectral_centroid(bright_seg) > _spectral_centroid(dark_seg) * 1.5


# ------------------------------------------------------------------ Live Multi-Out DrumKit & Session


def test_drum_kit_live_pads_render_stems_and_session_integration(
    tmp_path: Path,
) -> None:
    kit = DrumKit(pads={})
    # Live WavetableSynth kick pad (instrument with .render)
    live_kick_synth = WavetableSynth(
        "moog",
        cutoff_hz=600.0,
        attack_s=0.002,
        decay_s=0.12,
        sustain=0.0,
        release_s=0.05,
    )
    kit.set_pad(36, live_kick_synth, output_bus="kick")
    # Live callable snare/perc pad using render_kicker with velocity-responsive pitch/drive
    kit.set_pad(
        38,
        lambda velocity: render_kicker(
            start_freq_hz=180.0 + velocity * 0.5,
            end_freq_hz=70.0,
            decay_ms=180.0,
            distortion=0.1 + (velocity / 127.0) * 0.4,
            gain=0.4 + 0.6 * (velocity / 127.0),
        ),
        output_bus="snare",
    )
    # Static hat pads on shared "hats" bus with choke group
    kit.set_pad(42, "b-hat-tight", output_bus="hats")
    kit.set_pad(46, "b-openhat", output_bus="hats")

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=120),
        NoteEvent(pitch=36, start_beat=1.0, duration_beats=0.5, velocity=40),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=46, start_beat=0.5, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=42, start_beat=1.0, duration_beats=0.25, velocity=90),
    ]

    # Verify live pad velocity response (beat 0 vel=120 louder than beat 1 vel=40 on kick stem)
    stems = kit.render_stems(notes, timeline=tl, duration_beats=2.0)
    assert set(stems.keys()) == {"kick", "snare", "hats"}
    half = tl.beats_to_samples(1.0)
    kick_loud_rms = AudioBuffer(stems["kick"].data[:, :half]).rms_dbfs()
    kick_soft_rms = AudioBuffer(stems["kick"].data[:, half:]).rms_dbfs()
    assert kick_loud_rms > kick_soft_rms + 5.0

    # Verify stems sum identically to kit.render()
    mix = kit.render(notes, timeline=tl, duration_beats=2.0)
    summed = np.zeros_like(mix.data)
    for stem_buf in stems.values():
        summed += stem_buf.data
    assert np.allclose(summed, mix.data, atol=1e-5)

    # Verify Session.add_drum_kit integration creates separate buses and renders bus stems
    session = Session(bpm=120.0, bars=1.0, title="Live Drum Rack Test")
    tracks = session.add_drum_kit("kit", kit, notes, parent_bus="drums_master")
    assert set(tracks.keys()) == {"kick", "snare", "hats"}
    assert "kick" in session.buses
    assert "snare" in session.buses
    assert "hats" in session.buses
    assert "drums_master" in session.buses

    bundle = session.render(
        tmp_path / "drum_rack_out",
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        save_bus_stems=True,
    )
    assert bundle.mix_path.exists()
    assert "kick" in bundle.bus_stems
    assert "snare" in bundle.bus_stems
    assert "hats" in bundle.bus_stems
    assert bundle.bus_stems["kick"].peak_dbfs() > -30.0
    assert bundle.bus_stems["snare"].peak_dbfs() > -30.0
    assert bundle.bus_stems["hats"].peak_dbfs() > -30.0


def test_instrument_catalog_includes_new_engines() -> None:
    cat = instrument_catalog()
    assert "GranularSynth" in cat
    assert "MultiZoneSampler" in cat
    assert cat["GranularSynth"]["engine"] == "granular"
    assert cat["MultiZoneSampler"]["engine"] == "sampler"
    with pytest.raises(ValueError):
        GranularSynth(_sine_buf(440.0, 0.1), window="invalid")  # type: ignore[arg-type]


def test_parse_sfz_lfo_opcodes(tmp_path: Path) -> None:
    from vibewhl.instruments.sfz import parse_sfz

    sfz_file = tmp_path / "lfo_test.sfz"
    sfz_file.write_text(
        "<group> pitchlfo_freq=5.5 pitchlfo_depth=75 pitchlfo_delay=0.1 pitchlfo_fade=0.2\n"
        "<region> sample=tone.wav lokey=48 hikey=72 pitch_keycenter=60 "
        "amplfo_freq=3.0 amplfo_depth=6.0 amplfo_delay=0.05 amplfo_fade=0.15 "
        "fillfo_freq=2.5 fillfo_depth=1200 fillfo_delay=0.02 fillfo_fade=0.1\n",
        encoding="utf-8",
    )
    regions = parse_sfz(sfz_file)
    assert len(regions) == 1
    r = regions[0]
    assert r.pitchlfo_freq == pytest.approx(5.5)
    assert r.pitchlfo_depth == pytest.approx(75.0)
    assert r.pitchlfo_delay == pytest.approx(0.1)
    assert r.pitchlfo_fade == pytest.approx(0.2)
    assert r.amplfo_freq == pytest.approx(3.0)
    assert r.amplfo_depth == pytest.approx(6.0)
    assert r.amplfo_delay == pytest.approx(0.05)
    assert r.amplfo_fade == pytest.approx(0.15)
    assert r.fillfo_freq == pytest.approx(2.5)
    assert r.fillfo_depth == pytest.approx(1200.0)
    assert r.fillfo_delay == pytest.approx(0.02)
    assert r.fillfo_fade == pytest.approx(0.1)
