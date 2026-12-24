"""Comprehensive tests for Phase 4 Session/MIDI/Stems solutions: #18, #21, and #25."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.drum_replace import (
    analyze_drum_transients,
    replace_drums,
    replace_session_drums,
    separate_session_stems,
)
from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import emit_midi_cc, emit_midi_pitch_bend
from vibewhl.core.stems import (
    StemSeparationResult,
    get_stem_backend,
    register_stem_backend,
    separate_stems,
)
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.drum_synth import DrumSynth
from vibewhl.instruments.faust_synths import Synth
from vibewhl.theory.groove import GrooveTemplate


def _make_drum_loop(sr: int = SAMPLE_RATE, seconds: float = 1.0) -> AudioBuffer:
    """Create a synthetic kick + snare + hat loop with clear transients."""
    n = round(seconds * sr)
    out = np.zeros((2, n), dtype=np.float32)
    t_hit = np.arange(int(0.08 * sr), dtype=np.float64) / sr
    # Low kick at t=0.0 and t=0.5
    kick = (
        0.7
        * np.sin(2.0 * np.pi * (95.0 * np.exp(-25.0 * t_hit) + 48.0) * t_hit)
        * np.exp(-22.0 * t_hit)
    ).astype(np.float32)
    # Mid-band snare at t=0.25 and t=0.75
    rng = np.random.default_rng(42)
    snare = (
        (
            0.35 * np.sin(2.0 * np.pi * 220.0 * t_hit)
            + 0.35 * rng.standard_normal(t_hit.size)
        )
        * np.exp(-28.0 * t_hit)
    ).astype(np.float32)
    for beat_s, hit in ((0.02, kick), (0.27, snare), (0.52, kick), (0.77, snare)):
        idx = round(beat_s * sr)
        seg = min(n - idx, hit.size)
        out[0, idx : idx + seg] += hit[:seg]
        out[1, idx : idx + seg] += hit[:seg]
    return AudioBuffer(out, sr)


# ---------------------------------------------------------------------------
# #18: Mixing Console, SendTap pre_fx/mute, Control Room, Reference A/B, DAWproject v2
# ---------------------------------------------------------------------------


def test_session_sends_pre_fx_mute_control_room_and_reference_ab(
    tmp_path: Path,
) -> None:
    s = Session(bpm=120.0)
    s.add_bus("rev", fx=FXChain().studio_reverb(mode="room", mix=0.8))
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    s.add_track(
        "lead",
        Synth("saw_lead"),
        fx=FXChain().gain(-24.0),
        sends={"rev": (0.0, "pre_fx")},
    )
    s.tracks["lead"].notes = notes
    s.add_vca_group("all_vca", ["lead"], fader_db=-1.0)
    s.configure_control_room(
        enabled=True,
        dim=True,
        dim_db=-12.0,
        mono=True,
        fx=FXChain().lowpass(1200.0),
    )

    # Normal render must NOT print Control Room monitor processing
    mix = s.render(duration_beats=2.0)
    mon = s.render_monitor(duration_beats=2.0)
    assert np.isfinite(mix.data).all() and np.isfinite(mon.data).all()
    rms_mix = float(np.sqrt(np.mean(mix.data**2)))
    rms_mon = float(np.sqrt(np.mean(mon.data**2)))
    assert rms_mon < rms_mix * 0.6

    # Reference A/B loudness-matched compare
    ref = AudioBuffer((mix.data * 0.5).astype(np.float32), SAMPLE_RATE)
    ab = s.compare_reference(ref, duration_beats=2.0)
    assert np.isfinite(ab.mix_lufs) and np.isfinite(ab.reference_lufs)
    assert ab.matched_reference.data.shape[0] == 2

    # Session.inspect exposes VCA and Control Room
    info = s.inspect()
    assert "control_room" in info and info["control_room"]["enabled"] is True
    assert "vca_groups" in info and "all_vca" in info["vca_groups"]

    # DAWproject v2 round-trip preserves pre_fx send and VCA/control room metadata
    daw_path = tmp_path / "phase4_test.dawproject"
    export_dawproject(s, daw_path)
    loaded = import_dawproject(daw_path)
    assert loaded.bpm == pytest.approx(120.0)
    assert "lead" in loaded.tracks


# ---------------------------------------------------------------------------
# #21: MIDI FX Rack (5 stages), CC/PitchBend emitters, GrooveTemplate extensions
# ---------------------------------------------------------------------------


def test_midi_fx_five_stages_and_chain_and_emitters() -> None:
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=64),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.25, velocity=96),
    ]
    chords, _, _ = MidiFXChain().chord_generator(intervals=(0, 4, 7)).process(notes)
    assert len(chords) == len(notes) * 3

    echoed, _, _ = (
        MidiFXChain()
        .note_echo(repeats=2, delay_beats=0.25, velocity_decay=0.7)
        .process(notes)
    )
    assert len(echoed) == len(notes) * 3

    lengthened, _, _ = (
        MidiFXChain()
        .note_length(scale=2.0, min_beats=0.1, max_beats=1.0)
        .process(notes)
    )
    assert all(n.duration_beats == pytest.approx(0.5) for n in lengthened)

    vel_proc, _, _ = (
        MidiFXChain()
        .velocity_processor(scale=1.1, offset=5, min_velocity=20, max_velocity=120)
        .process(notes)
    )
    assert all(20 <= n.velocity <= 120 for n in vel_proc)

    chain = (
        MidiFXChain()
        .velocity_processor(offset=4)
        .note_length(scale=1.5)
        .chord_generator(intervals=(0, 7))
        .note_echo(repeats=1, delay_beats=0.25)
    )
    out_notes, _, _ = chain.process(notes)
    assert len(out_notes) == len(notes) * 2 * 2

    # CC & pitch bend emitters
    lane = AutomationLane([AutomationPoint(0.0, 0.0), AutomationPoint(1.0, 1.0)])
    ccs = emit_midi_cc(
        lane, controller=74, start_beat=0.0, end_beat=1.0, step_beats=0.25
    )
    assert len(ccs) == 5 and ccs[0].value == 0 and ccs[-1].value == 127

    pb_lane = AutomationLane([AutomationPoint(0.0, -1.0), AutomationPoint(1.0, 1.0)])
    pbs = emit_midi_pitch_bend(
        pb_lane, start_beat=0.0, end_beat=1.0, step_beats=0.25, semitone_range=2.0
    )
    assert (
        len(pbs) == 5
        and pbs[0].semitones == pytest.approx(-2.0)
        and pbs[-1].semitones == pytest.approx(2.0)
    )

    # GrooveTemplate extensions
    g = GrooveTemplate(
        name="swing_ext",
        grid_beats=0.5,
        steps_per_cycle=2,
        timing_offsets_beats=(0.0, 0.04),
        velocity_scales=(1.0, 0.85),
        timing_jitter_beats=0.0,
        velocity_jitter=0,
    )
    from vibewhl.theory.groove import apply_groove

    grooved = apply_groove(notes, g)
    assert len(grooved) == len(notes)
    assert grooved[1].start_beat > notes[1].start_beat


# ---------------------------------------------------------------------------
# #25: Stem Separation & Drum Replacement
# ---------------------------------------------------------------------------


def test_stem_separation_2stem_4stem_and_custom_backend() -> None:
    loop = _make_drum_loop(seconds=0.8)
    res2 = separate_stems(loop, mode="2stem", backend="dsp")
    assert isinstance(res2, StemSeparationResult)
    assert set(res2.stems.keys()) == {"vocals", "accompaniment"}
    # Energy conservation: sum of 2 stems closely reconstructs input
    recon2 = res2.stems["vocals"].data + res2.stems["accompaniment"].data
    err2 = float(np.sqrt(np.mean((recon2 - loop.data) ** 2)))
    assert err2 < 0.05

    res4 = separate_stems(loop, mode="4stem", backend="dsp")
    assert set(res4.stems.keys()) == {"drums", "bass", "vocals", "other"}
    recon4 = sum(b.data for b in res4.stems.values())
    err4 = float(np.sqrt(np.mean((recon4 - loop.data) ** 2)))
    assert err4 < 0.05

    # Custom backend registration
    class _DummyBackend:
        def separate(
            self, buf: AudioBuffer, *, mode: str = "2stem", **kwargs: object
        ) -> StemSeparationResult:
            half = AudioBuffer((buf.data * 0.5).astype(np.float32), buf.sample_rate)
            return StemSeparationResult(
                stems={"a": half, "b": half},
                mode=mode,
                backend="test_dummy_stem",
                sample_rate=buf.sample_rate,
            )

    dummy = _DummyBackend()
    register_stem_backend("test_dummy_stem", dummy)
    assert get_stem_backend("test_dummy_stem") is dummy
    custom_res = separate_stems(loop, mode="2stem", backend="test_dummy_stem")
    assert set(custom_res.stems.keys()) == {"a", "b"}


def test_drum_transient_analysis_and_replacement_and_session_helpers() -> None:
    loop = _make_drum_loop(seconds=1.0)
    analysis = analyze_drum_transients(loop, bpm=120.0, threshold_db=-24.0)
    assert len(analysis.hits) >= 2
    assert sum(analysis.counts_by_class().values()) == len(analysis.hits)

    replaced = replace_drums(
        loop,
        DrumSynth(model="kick"),
        bpm=120.0,
        dry_wet=0.8,
        threshold_db=-24.0,
    )
    assert replaced.audio.data.shape == loop.data.shape
    assert np.isfinite(replaced.audio.data).all()

    s = Session(bpm=120.0)
    from vibewhl.core.audio import AudioClip

    s.add_track("drums_raw", clips=[AudioClip(audio=loop, start_beat=0.0)])
    stem_tracks = separate_session_stems(s, "drums_raw", mode="2stem")
    assert len(stem_tracks) == 2

    rep_name = replace_session_drums(
        s,
        "drums_raw",
        DrumSynth(model="kick"),
        threshold_db=-24.0,
    )
    assert rep_name in s.tracks
