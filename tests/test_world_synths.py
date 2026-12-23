"""Phase 4 test suite: Expressive Synth, Faust World Instruments, DrumKit, SFZ, and Wavetable upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationLane,
    CCEvent,
    DrumKit,
    FXChain,
    NoteEvent,
    PitchBendEvent,
    SFZInstrument,
    Synth,
    Timeline,
)
from vibewhl.core.modulation import LFO
from vibewhl.instruments import WORLD_SYNTH_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.wavetable import WavetableSynth


def _peak_freq_hz(mono: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    if mono.size < 64:
        return 0.0
    win = np.hanning(mono.size)
    spec = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    # Ignore DC bin
    spec[0] = 0.0
    return float(freqs[int(np.argmax(spec))])


def _spectral_centroid_hz(mono: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win)) + 1e-12
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    return float(np.sum(freqs * mag) / np.sum(mag))


class _QuarterToneTuning:
    """Simple microtonal tuning shifting every note up by +50 cents (quarter-tone)."""

    def note_to_hz(self, midi_note: int) -> float:
        return 440.0 * (2.0 ** ((midi_note - 69 + 0.5) / 12.0))


# ---------------------------------------------------------------------------
# Phase 4A — Synth (Faust DSP Engine) Upgrades
# ---------------------------------------------------------------------------


def test_synth_acid_303_param_automation_sweeps_centroid() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=45, start_beat=0.0, duration_beats=4.0, velocity=115)]
    lane = AutomationLane.from_pairs([(0.0, 0.08), (4.0, 0.78)])
    buf = Synth("acid_303").render(
        notes, timeline=tl, duration_beats=4.0, param_automation={"cutoff": lane}
    )
    assert buf.data.shape == (2, tl.beats_to_samples(4.0))
    assert np.all(np.isfinite(buf.data))

    early = buf.data[0, SAMPLE_RATE // 8 : SAMPLE_RATE // 2]
    late = buf.data[0, int(SAMPLE_RATE * 1.4) : int(SAMPLE_RATE * 1.85)]
    c_early = _spectral_centroid_hz(early)
    c_late = _spectral_centroid_hz(late)
    assert c_late > c_early * 1.35, (
        f"Expected cutoff sweep to brighten: early={c_early:.1f}, late={c_late:.1f}"
    )


def test_synth_pitch_bend_and_microtonal_tuning() -> None:
    tl = Timeline(bpm=120.0)
    # Use a pure-ish tone (rhodes_ep / sub_808) or custom sine synth for crisp FFT peak verification
    sine_dsp = """
declare name "pure_sine";
import("stdfaust.lib");
freq = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");
env = en.adsr(0.005, 0.05, 0.9, 0.05, gate);
sig = os.osc(freq) * env * gain;
process = sig, sig;
effect = _, _;
"""
    synth = Synth("pure_sine", dsp_code=sine_dsp)
    note = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=2.0, velocity=110)]

    # 1. Microtonal tuning (+50 cents -> ~452.89 Hz instead of 440.0 Hz)
    buf_micro = synth.render(
        note, timeline=tl, duration_beats=2.0, tuning=_QuarterToneTuning()
    )
    peak_micro = _peak_freq_hz(buf_micro.data[0, 4800:36000])
    assert abs(peak_micro - 452.89) < 4.0, (
        f"Expected ~452.89 Hz, got {peak_micro:.2f} Hz"
    )

    # 2. PitchBendEvent (+2 semitones at beat 1.0 -> 493.88 Hz)
    bends = [
        PitchBendEvent(semitones=0.0, beat=0.0),
        PitchBendEvent(semitones=2.0, beat=1.0),
    ]
    buf_pb = synth.render(note, timeline=tl, duration_beats=2.0, pitch_bends=bends)
    early_hz = _peak_freq_hz(buf_pb.data[0, 2400:10000])
    late_hz = _peak_freq_hz(buf_pb.data[0, 28000:42000])
    assert late_hz > early_hz + 35.0, (
        f"Expected pitch bend up: early={early_hz:.1f}, late={late_hz:.1f}"
    )


def test_synth_slide_and_cc_events_and_oversample() -> None:
    tl = Timeline(bpm=120.0)
    # Per-note slide from A4 (440 Hz) to A5 (880 Hz) verified against non-slide jump control
    sine_dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
env = en.adsr(0.005, 0.05, 1.0, 0.05, gate);
process = (os.osc(freq) * gain * env) <: _, _;
effect = _, _;
"""
    notes_slide = [
        NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=110),
        NoteEvent(
            pitch=81, start_beat=1.0, duration_beats=1.0, velocity=110, slide=True
        ),
    ]
    notes_jump = [
        NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=110),
        NoteEvent(
            pitch=81, start_beat=1.0, duration_beats=1.0, velocity=110, slide=False
        ),
    ]
    sine_synth = Synth("test_sine_slide", dsp_code=sine_dsp)
    buf_slide = sine_synth.render(notes_slide, timeline=tl, duration_beats=2.2)
    buf_jump = sine_synth.render(notes_jump, timeline=tl, duration_beats=2.2)
    assert np.all(np.isfinite(buf_slide.data))
    assert float(np.max(np.abs(buf_slide.data))) > 0.05
    # Around midpoint of beat 1..2 (0.70s..0.78s), slide is near geometric mean (~622 Hz) while jump is 880 Hz
    mid_lo = tl.seconds_to_samples(0.70)
    mid_hi = tl.seconds_to_samples(0.78)
    mid_slide_hz = _peak_freq_hz(buf_slide.data[0, mid_lo:mid_hi])
    mid_jump_hz = _peak_freq_hz(buf_jump.data[0, mid_lo:mid_hi])
    assert 520.0 < mid_slide_hz < 760.0, (
        f"Expected intermediate glide freq, got {mid_slide_hz:.1f} Hz"
    )
    assert mid_jump_hz > 830.0, (
        f"Expected control jump near 880 Hz, got {mid_jump_hz:.1f} Hz"
    )
    assert mid_jump_hz - mid_slide_hz > 100.0

    # CC64 sustain pedal extends short note into tail
    short_note = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=110)
    ]
    buf_dry = Synth("supersaw").render(short_note, timeline=tl, duration_beats=2.0)
    buf_sus = Synth("supersaw").render(
        short_note,
        timeline=tl,
        duration_beats=2.0,
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.0),
            CCEvent(controller=64, value=0, beat=1.75),
        ],
    )
    tail_dry = float(np.sqrt(np.mean(buf_dry.data[:, 30000:40000] ** 2)))
    tail_sus = float(np.sqrt(np.mean(buf_sus.data[:, 30000:40000] ** 2)))
    assert tail_sus > tail_dry * 2.0, (
        f"Expected CC64 sustain to hold tail: dry={tail_dry}, sus={tail_sus}"
    )

    # Safe 2x oversampling on acid_303 (no NaN, canonical length)
    buf_os = Synth("acid_303", oversample=2).render(
        [NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=120)],
        timeline=tl,
        duration_beats=1.2,
    )
    assert buf_os.sample_rate == SAMPLE_RATE
    assert buf_os.num_samples == tl.beats_to_samples(1.2)
    assert np.all(np.isfinite(buf_os.data))
    assert float(np.max(np.abs(buf_os.data))) > 0.05


# ---------------------------------------------------------------------------
# Phase 4B — Faust Physical-Model, Modal & Formant World Instruments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", sorted(WORLD_SYNTH_PRESETS))
def test_world_synth_compiles_and_renders_clean_audio(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    pitch = (
        48
        if preset in ("taiko", "gamelan_gong", "cello_bowed", "frame_drum", "djembe")
        else 64
    )
    notes = [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.4, velocity=105)]
    buf = Synth(preset).render(notes, timeline=tl, duration_beats=0.5)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.shape[0] == 2
    assert np.all(np.isfinite(buf.data)), f"{preset} produced NaN/Inf"
    peak = float(np.max(np.abs(buf.data)))
    assert 0.005 < peak < 2.0, f"{preset} peak out of ear-safe range: {peak}"


_WORLD_PLUCKED_PRESETS = (
    "oud",
    "sitar",
    "koto",
    "guzheng",
    "harp",
    "acoustic_guitar",
    "santoor",
    "yangqin",
)


def _fundamental_freq_hz(
    mono: np.ndarray, expected_hz: float, sr: int = SAMPLE_RATE
) -> float:
    win = np.hanning(mono.size)
    nfft = 1 << 18
    spec = np.abs(np.fft.rfft(mono * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mask = (freqs >= expected_hz * 0.85) & (freqs <= expected_hz * 1.15)
    indices = np.flatnonzero(mask)
    idx = int(indices[int(np.argmax(spec[indices]))])
    if 0 < idx < spec.size - 1:
        y0 = float(np.log(spec[idx - 1] + 1e-12))
        y1 = float(np.log(spec[idx] + 1e-12))
        y2 = float(np.log(spec[idx + 1] + 1e-12))
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
        return float((idx + delta) * (sr / nfft))
    return float(freqs[idx])


@pytest.mark.parametrize("preset", _WORLD_PLUCKED_PRESETS)
def test_world_plucked_strings_pitch_accuracy(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    params = {"drone_level": 0.0} if preset == "sitar" else None
    synth = Synth(preset, params=params)
    for midi_pitch, label in ((60, "C4"), (69, "A4"), (72, "C5"), (84, "C6")):
        expected_hz = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
        notes = [
            NoteEvent(
                pitch=midi_pitch, start_beat=0.0, duration_beats=1.2, velocity=110
            )
        ]
        buf = synth.render(notes, timeline=tl, duration_beats=1.2)
        steady = buf.data[0, int(0.08 * SAMPLE_RATE) : int(0.58 * SAMPLE_RATE)]
        measured_hz = _fundamental_freq_hz(steady, expected_hz)
        cents_err = 1200.0 * float(np.log2(measured_hz / expected_hz))
        assert abs(cents_err) <= 5.0, (
            f"{preset} {label} ({expected_hz:.2f} Hz) measured {measured_hz:.2f} Hz "
            f"({cents_err:+.2f} cents, exceeds +/-5 cents)"
        )


def test_vocal_formant_vowel_morphing() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=57, start_beat=0.0, duration_beats=2.0, velocity=110)]
    buf_i = Synth("vocal_formant", params={"vowel": 2.0}).render(
        notes, timeline=tl, duration_beats=2.0
    )
    buf_u = Synth("vocal_formant", params={"vowel": 4.0}).render(
        notes, timeline=tl, duration_beats=2.0
    )
    # "i" (F2=2290 Hz) has a substantially higher spectral centroid than "u" (F2=870 Hz)
    c_i = _spectral_centroid_hz(buf_i.data[0, 10000:40000])
    c_u = _spectral_centroid_hz(buf_u.data[0, 10000:40000])
    assert c_i > c_u * 1.25, (
        f"Expected vowel 'i' brighter than 'u': i={c_i:.1f}, u={c_u:.1f}"
    )


# All 28 presets previously widened with fixed right-channel de.delay(N, D)
# mapped to their former delay D (samples @ 48 kHz) whose first mono comb notch
# sat at SR / (2 * D) Hz.
_FORMER_HAAS_DELAY_PRESETS: dict[str, int] = {
    "oud": 19,
    "sitar": 23,
    "koto": 15,
    "harp": 29,
    "acoustic_guitar": 17,
    "erhu": 13,
    "violin_bowed": 21,
    "cello_bowed": 27,
    "shakuhachi": 17,
    "bansuri": 15,
    "ney": 19,
    "flute_physical": 11,
    "gamelan_gong": 47,
    "tabla": 13,
    "mridangam": 17,
    "taiko": 23,
    "frame_drum": 15,
    "djembe": 11,
    "vocal_formant": 23,
    "pluck": 17,
    "pluck_guitar": 17,
    "music_box": 11,
    "marimba": 7,
    "kalimba": 9,
    "rave_piano": 11,
    "eerie_music_box": 15,
    "lynx_pluck": 9,
    "modal_mallet": 9,
}

# Drums whose freq slider max is below SR / (2 * D); use a high in-range pitch
# whose upper modes / harmonics excite the former comb-notch region.
_MONO_TEST_PITCH_OVERRIDES: dict[str, int] = {
    "taiko": 60,
    "frame_drum": 72,
    "djembe": 75,
    "mridangam": 77,
    "tabla": 82,
}


@pytest.mark.parametrize("preset", sorted(_FORMER_HAAS_DELAY_PRESETS))
def test_widened_synth_presets_are_mono_compatible(preset: str) -> None:
    dsp_code = SYNTH_PRESETS[preset]
    assert "de.delay" not in dsp_code, f"{preset} still contains a fixed Haas de.delay"
    assert "_ms_widen" in dsp_code, f"{preset} should use shared _ms_widen helper"

    former_delay = _FORMER_HAAS_DELAY_PRESETS[preset]
    notch_hz = SAMPLE_RATE / (2.0 * former_delay)
    midi = _MONO_TEST_PITCH_OVERRIDES.get(
        preset,
        round(69.0 + 12.0 * float(np.log2(notch_hz / 440.0))),
    )
    f0_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))

    tl = Timeline(bpm=120.0)
    buf = Synth(preset).render(
        [NoteEvent(pitch=midi, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.2,
    )
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.shape[0] == 2
    assert np.all(np.isfinite(buf.data)), f"{preset} produced NaN/Inf"
    peak = float(np.max(np.abs(buf.data)))
    assert 0.005 < peak < 2.0, f"{preset} peak out of ear-safe range: {peak}"

    left = buf.data[0]
    right = buf.data[1]
    mono = 0.5 * (left + right)
    side = 0.5 * (left - right)

    win = np.hanning(left.size)
    spec_l = np.abs(np.fft.rfft(left * win))
    spec_m = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(left.size, 1.0 / SAMPLE_RATE)

    fund_mask = (freqs >= f0_hz * 0.95) & (freqs <= f0_hz * 1.05)
    fund_diff_db = float(
        10.0
        * np.log10(
            (np.sum(spec_m[fund_mask] ** 2) + 1e-20)
            / (np.sum(spec_l[fund_mask] ** 2) + 1e-20)
        )
    )
    assert abs(fund_diff_db) <= 3.0, (
        f"{preset} mono fundamental drifted {fund_diff_db:+.2f} dB vs L at {f0_hz:.1f} Hz"
    )

    band_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    band_diff_db = float(
        10.0
        * np.log10(
            (np.sum(spec_m[band_mask] ** 2) + 1e-20)
            / (np.sum(spec_l[band_mask] ** 2) + 1e-20)
        )
    )
    assert abs(band_diff_db) <= 3.0, (
        f"{preset} mono band energy drifted {band_diff_db:+.2f} dB vs L"
    )

    mid_rms = float(np.sqrt(np.mean(mono**2)))
    side_rms = float(np.sqrt(np.mean(side**2)))
    assert side_rms > mid_rms * 0.05, (
        f"{preset} lost stereo width: side_rms={side_rms:.6f}, mid_rms={mid_rms:.6f}"
    )


def test_widened_synth_top_level_parser_and_oversampling() -> None:
    from vibewhl.instruments.faust_synths import (
        _find_top_level_defs,
        _has_non_identity_effect,
        _rewrite_dsp_bypass_effect,
    )

    for preset in ("harp", "gamelan_gong", "pluck", "rave_piano", "vocal_formant"):
        dsp = SYNTH_PRESETS[preset]
        assert len(_find_top_level_defs(dsp, "process")) == 1
        assert len(_find_top_level_defs(dsp, "effect")) == 1
        assert _has_non_identity_effect(dsp)
        bypassed = _rewrite_dsp_bypass_effect(dsp)
        assert not _has_non_identity_effect(bypassed)

    tl = Timeline(bpm=120.0)
    for preset in ("harp", "pluck", "gamelan_gong"):
        for os_factor in (2, 4):
            buf = Synth(preset, oversample=os_factor).render(
                [NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=100)],
                timeline=tl,
                duration_beats=0.75,
            )
            assert buf.sample_rate == SAMPLE_RATE
            assert buf.num_samples == tl.beats_to_samples(0.75)
            assert np.all(np.isfinite(buf.data)), (
                f"{preset} oversample={os_factor} produced NaN/Inf"
            )
            peak = float(np.max(np.abs(buf.data)))
            assert 0.005 < peak < 2.0, f"{preset} oversample={os_factor} peak={peak}"


# ---------------------------------------------------------------------------
# Phase 4C — DrumKit, SFZInstrument, and WavetableSynth Upgrades
# ---------------------------------------------------------------------------


def test_drumkit_choke_groups_and_per_pad_controls() -> None:
    tl = Timeline(bpm=120.0)
    # Create a long synthetic open-hat tone (1.0 s) and short closed-hat click (0.04 s)
    t_open = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    open_hat = AudioBuffer(
        np.vstack([0.5 * np.sin(2 * np.pi * 6000 * t_open)] * 2).astype(np.float32)
    )
    closed_hat = AudioBuffer(np.zeros((2, int(0.04 * SAMPLE_RATE)), dtype=np.float32))

    kit = DrumKit(
        pads={46: open_hat, 42: closed_hat},
        choke_groups={42: [46]},
        choke_fade_ms=4.0,
    )
    notes = [
        NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.5, velocity=127),
        NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=127),
    ]
    buf = kit.render(notes, timeline=tl, duration_beats=2.0)
    choke_idx = tl.beats_to_samples(0.5)
    after_fade = choke_idx + round(0.010 * SAMPLE_RATE)

    before_rms = float(np.sqrt(np.mean(buf.data[:, 1000 : choke_idx - 100] ** 2)))
    after_rms = float(np.sqrt(np.mean(buf.data[:, after_fade:] ** 2)))
    assert before_rms > 0.2
    assert after_rms < 1e-5, f"Expected open hat choked to silence, got RMS={after_rms}"

    # Per-pad gain_db, pan, tune_semitones, FXChain, velocity layers & round-robin
    soft_hit = AudioBuffer(np.full((2, 2400), 0.1, dtype=np.float32))
    hard_hit = AudioBuffer(np.full((2, 2400), 0.6, dtype=np.float32))
    kit2 = DrumKit(pads={})
    kit2.set_pad(
        38,
        [(0, 70, soft_hit), (71, 127, hard_hit)],
        gain_db=0.0,
        pan=1.0,
        tune_semitones=2.0,
        fx=FXChain().gain(-1.0),
    )
    buf2 = kit2.render(
        [
            NoteEvent(pitch=38, start_beat=0.0, duration_beats=0.25, velocity=50),
            NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.25, velocity=120),
        ],
        timeline=tl,
        duration_beats=1.5,
    )
    # Hard panned right -> R channel >> L channel
    assert (
        float(np.max(np.abs(buf2.data[1]))) > float(np.max(np.abs(buf2.data[0]))) * 10.0
    )
    # Second hit (velocity 120 -> hard_hit) much louder than first hit (velocity 50 -> soft_hit)
    h1_peak = float(np.max(np.abs(buf2.data[1, :2000])))
    h2_peak = float(
        np.max(
            np.abs(
                buf2.data[1, tl.beats_to_samples(1.0) : tl.beats_to_samples(1.0) + 2000]
            )
        )
    )
    assert h2_peak > h1_peak * 4.0


def test_sfz_pitch_bend_choke_filter_release_and_tuning(tmp_path: Path) -> None:
    # Synthesize 3 tiny WAV samples in tmp_path
    sr = SAMPLE_RATE
    t_tone = np.arange(sr, dtype=np.float32) / sr
    # Bright saw-like multi-harmonic tone at 440 Hz (A4 = MIDI 69)
    tone = (
        sum(np.sin(2 * np.pi * 440.0 * k * t_tone) / k for k in range(1, 8)).astype(
            np.float32
        )
        * 0.35
    )
    sf.write(str(tmp_path / "tone.wav"), tone, sr)

    # Long ringing open hat (0.8 s) and short silent closed hat (0.02 s)
    t_hat = np.arange(int(0.8 * sr), dtype=np.float32) / sr
    hat = (0.4 * np.sin(2 * np.pi * 5000.0 * t_hat)).astype(np.float32)
    sf.write(str(tmp_path / "open_hat.wav"), hat, sr)
    sf.write(
        str(tmp_path / "closed_hat.wav"), np.zeros(int(0.02 * sr), dtype=np.float32), sr
    )

    # Short damper release click (0.05 s)
    t_rel = np.arange(int(0.05 * sr), dtype=np.float32) / sr
    rel_wav = (
        0.5 * np.sin(2 * np.pi * 1200.0 * t_rel) * np.linspace(1.0, 0.0, t_rel.size)
    ).astype(np.float32)
    sf.write(str(tmp_path / "release.wav"), rel_wav, sr)

    sfz_text = """
<region> sample=tone.wav key=69 cutoff=600 fil_type=lpf_2p resonance=2.0 cutoff_oncc74=4800 amp_velcurve_64=0.5 amp_velcurve_127=1.0
<region> sample=release.wav key=69 trigger=release
<region> sample=open_hat.wav key=46 loop_mode=one_shot group=1 off_by=2 off_mode=fast
<region> sample=closed_hat.wav key=42 loop_mode=one_shot group=2
"""
    sfz_file = tmp_path / "test_phase4.sfz"
    sfz_file.write_text(sfz_text, encoding="utf-8")

    inst = SFZInstrument(sfz_file)
    tl = Timeline(bpm=120.0)

    # 1. PitchBendEvent shifts pitch up by +3 semitones
    buf_pb = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.5, velocity=110)],
        timeline=tl,
        duration_beats=1.6,
        pitch_bends=[PitchBendEvent(semitones=3.0, beat=0.0)],
    )
    pk_pb = _peak_freq_hz(buf_pb.data[0, 4800:28000])
    expected_pb = 440.0 * (2.0 ** (3.0 / 12.0))
    assert abs(pk_pb - expected_pb) < 6.0, (
        f"Expected ~{expected_pb:.1f} Hz, got {pk_pb:.1f} Hz"
    )

    # 2. Microtonal TuningSystem (+50 cents -> ~452.89 Hz)
    buf_tune = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.5, velocity=110)],
        timeline=tl,
        duration_beats=1.6,
        tuning=_QuarterToneTuning(),
    )
    pk_tune = _peak_freq_hz(buf_tune.data[0, 4800:28000])
    assert abs(pk_tune - 452.89) < 6.0, f"Expected ~452.89 Hz, got {pk_tune:.1f} Hz"

    # 3. CC74 filter modulation brightens filtered tone
    buf_dark = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.1,
        cc_events=[CCEvent(controller=74, value=0, beat=0.0)],
    )
    buf_bright = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.1,
        cc_events=[CCEvent(controller=74, value=127, beat=0.0)],
    )
    assert (
        _spectral_centroid_hz(buf_bright.data[0, 2000:20000])
        > _spectral_centroid_hz(buf_dark.data[0, 2000:20000]) * 1.3
    )

    # 4. group / off_by choke group silences open hat (46) when closed hat (42) hits
    buf_open_only = inst.render(
        [NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.25, velocity=120)],
        timeline=tl,
        duration_beats=1.5,
    )
    buf_choke = inst.render(
        [
            NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.25, velocity=120),
            NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=120),
        ],
        timeline=tl,
        duration_beats=1.5,
    )
    choke_idx = tl.beats_to_samples(0.5)
    open_after_rms = float(
        np.sqrt(np.mean(buf_open_only.data[:, choke_idx + 1000 :] ** 2))
    )
    assert open_after_rms > 0.02, (
        f"Expected unchoked open hat energy after choke point, got RMS={open_after_rms}"
    )
    after_rms = float(np.sqrt(np.mean(buf_choke.data[:, choke_idx + 1000 :] ** 2)))
    assert after_rms < 1e-4, (
        f"Expected SFZ off_by choke to silence open hat, got RMS={after_rms}"
    )

    # 5. Opt-in trigger=release adds release sample energy after note-off
    buf_no_rel = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=110)],
        timeline=tl,
        duration_beats=1.0,
        release_override=0.005,
        enable_release_triggers=False,
    )
    buf_with_rel = inst.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=110)],
        timeline=tl,
        duration_beats=1.0,
        release_override=0.005,
        enable_release_triggers=True,
    )
    off_idx = tl.beats_to_samples(0.5)
    diff_rms = float(
        np.sqrt(
            np.mean(
                (
                    buf_with_rel.data[:, off_idx : off_idx + 2000]
                    - buf_no_rel.data[:, off_idx : off_idx + 2000]
                )
                ** 2
            )
        )
    )
    assert diff_rms > 0.05, (
        f"Expected release trigger sample after note-off, diff_rms={diff_rms}"
    )


def test_wavetable_custom_filter_adsr_modulation_and_tuning() -> None:
    tl = Timeline(bpm=120.0)
    # 1. Custom 1D numpy wavetable + bundled single-cycle WAV ("shapes/additive.wav")
    x = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    custom_wave = (np.sin(x) + 0.5 * np.sin(2 * x) + 0.25 * np.sin(3 * x)).astype(
        np.float32
    )

    wt = WavetableSynth(
        wavetable=custom_wave,
        wavetable_b="shapes/additive.wav",
        cutoff_hz=450.0,
        resonance=3.5,
        env_amount=3.0,  # +3 octaves filter envelope
        flt_attack_s=0.005,
        flt_decay_s=0.12,
        flt_sustain=0.0,
    )
    notes = [NoteEvent(pitch=57, start_beat=0.0, duration_beats=2.0, velocity=115)]
    morph_lfo = LFO(rate_hz=2.0, depth=1.0, bipolar=False)
    cutoff_lane = AutomationLane.from_pairs([(0.0, 350.0), (2.0, 4200.0)])

    buf = wt.render(
        notes,
        timeline=tl,
        duration_beats=2.0,
        param_automation={"morph": morph_lfo, "cutoff_hz": cutoff_lane},
    )
    assert np.all(np.isfinite(buf.data))
    assert float(np.max(np.abs(buf.data))) > 0.05

    # Verify cutoff automation sweeps spectral centroid upward
    c_early = _spectral_centroid_hz(buf.data[0, 8000:18000])
    c_late = _spectral_centroid_hz(buf.data[0, 34000:44000])
    assert c_late > c_early * 1.2, (
        f"Expected Wavetable cutoff automation sweep: early={c_early:.1f}, late={c_late:.1f}"
    )

    # 2. Microtonal tuning support on WavetableSynth
    sine_tbl = np.sin(np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)).astype(
        np.float32
    )
    wt_sine = WavetableSynth(
        wavetable=sine_tbl, unison_detune_cents=0.0, cutoff_hz=18000.0
    )
    buf_micro = wt_sine.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.5, velocity=110)],
        timeline=tl,
        duration_beats=1.5,
        tuning=_QuarterToneTuning(),
    )
    pk = _peak_freq_hz(buf_micro.data[0, 4800:28000])
    assert abs(pk - 452.89) < 4.0, f"Expected ~452.89 Hz, got {pk:.2f} Hz"
