"""Tests for Group A: #11 (unified bounce-in-place) and #26 (clip serialization, pruning, freeze ordering)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from vibewhl.assembly import Session
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.freeze import FREEZE_CACHE_VERSION, serialize_clip
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import LFO, EnvelopeFollower
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip
from vibewhl.core.timeline import NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx import FXChain


def _tone_buffer(
    freq: float = 220.0, duration_sec: float = 1.0, amp: float = 0.25
) -> AudioBuffer:
    n = round(duration_sec * 48000)
    t = np.arange(n, dtype=np.float32) / 48000.0
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig], axis=0))


def test_freeze_cache_version_is_3() -> None:
    assert FREEZE_CACHE_VERSION == 3


def test_serialize_clip_pattern_clip_and_expression_fields() -> None:
    note_a = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=1.0,
        velocity=100,
        fine_pitch_cents=12.5,
        pan=-0.25,
        slide=True,
        porta=False,
        chance=0.75,
        velocity_range=8,
        mod_x=0.3,
        mod_y=0.7,
        expression=NoteExpression(pitch=[(0.0, 0.0), (1.0, 1.5)]),
    )
    note_b = note_a.model_copy(update={"fine_pitch_cents": -5.0, "pan": 0.4})
    pb_a = PitchBendEvent(semitones=1.5, beat=0.5, bend_range=2.0)
    pb_b = PitchBendEvent(semitones=-1.5, beat=0.5, bend_range=12.0)

    clip_a = PatternClip(
        pattern=Pattern(notes=[note_a], pitch_bends=[pb_a]),
        start_beat=0.0,
        gain_db=-3.0,
        seed=42,
        track_lane="lead",
        groove="mpc_16_58",
        groove_amount=0.8,
        groove_quantize=0.25,
        follow_key=True,
        key_mode="transpose",
        midi_fx=MidiFXChain().humanize(),
    )
    clip_b = PatternClip(
        pattern=Pattern(notes=[note_b], pitch_bends=[pb_b]),
        start_beat=0.0,
        gain_db=-3.0,
        seed=42,
        track_lane="lead",
        groove="mpc_16_58",
        groove_amount=0.8,
        groove_quantize=0.25,
        follow_key=True,
        key_mode="transpose",
        midi_fx=MidiFXChain().humanize(),
    )
    ser_a = serialize_clip(clip_a)
    ser_b = serialize_clip(clip_b)
    assert ser_a["gain_db"] == -3.0
    assert ser_a["seed"] == 42
    assert "track_lane" not in ser_a  # non-audio metadata ignored by freeze hash
    assert ser_a["groove"] == "mpc_16_58"
    assert ser_a["follow_key"] is True
    assert ser_a["key_mode"] == "transpose"
    assert ser_a["midi_fx"] is not None
    assert ser_a["pattern"]["notes"][0]["fine_pitch_cents"] == 12.5
    assert ser_a["pattern"]["notes"][0]["slide"] is True
    assert ser_a["pattern"]["notes"][0]["mod_x"] == 0.3
    assert ser_a["pattern"]["pitch_bends"][0]["semitones"] == 1.5
    assert ser_a["pattern"]["pitch_bends"][0]["bend_range"] == 2.0
    assert ser_a != ser_b


def test_serialize_clip_audio_clip_real_fields() -> None:
    buf = _tone_buffer(duration_sec=0.5)
    clip_a = AudioClip(
        source=buf,
        start_beat=0.0,
        fade_in_ms=5.0,
        fade_out_ms=10.0,
        stretch_rate=1.25,
        pan=-0.3,
        declick=False,
        fade_curve="equal_power",
        loop=True,
        loop_start_beats=0.0,
        loop_end_beats=1.0,
        loop_crossfade_ms=4.0,
        source_bpm=120.0,
        tempo_sync=True,
        transpose_semitones=2.0,
        detune_cents=15.0,
        formant_shift=1.0,
        warp_units="beats",
    )
    ser = serialize_clip(clip_a)
    assert ser["fade_in_ms"] == 5.0
    assert ser["fade_out_ms"] == 10.0
    assert ser["stretch_rate"] == 1.25
    assert ser["pan"] == -0.3
    assert ser["declick"] is False
    assert ser["fade_curve"] == "equal_power"
    assert ser["loop_start_beats"] == 0.0
    assert ser["loop_end_beats"] == 1.0
    assert ser["tempo_sync"] is True
    assert ser["transpose_semitones"] == 2.0
    assert ser["detune_cents"] == 15.0
    assert ser["formant_shift"] == 1.0
    assert ser["warp_units"] == "beats"
    for nonexistent in (
        "fade_in_sec",
        "fade_out_sec",
        "fade_in_beats",
        "fade_out_beats",
        "time_stretch_ratio",
    ):
        assert nonexistent not in ser


def test_bounce_in_place_enforces_unfrozen_trigger_deps_and_uses_frozen_source() -> (
    None
):
    s = Session(bpm=120, bars=1)
    s.add_track("kick", _tone_buffer(60.0, 2.0, 0.5))
    s.add_track(
        "pad",
        _tone_buffer(220.0, 2.0, 0.3),
        fx=FXChain().gain(0.0),
    )
    s.add_modulation(
        source=EnvelopeFollower(),
        target="track:pad.fx.0.gain_db",
        depth=-12.0,
        trigger="kick",
    )
    with pytest.raises(ValueError, match="unfrozen track"):
        s.bounce_in_place("pad", include_fx=True)

    s.freeze_track("kick", mode="source_only")
    clip = s.bounce_in_place("pad", include_fx=True, keep_source=False)
    assert isinstance(clip, AudioClip)
    assert s.tracks["pad"].fx is None
    assert s.modulations == []


def test_bounce_in_place_preserves_unbaked_automation_clips_and_prunes_baked() -> None:
    s = Session(bpm=120, bars=1)
    baked_auto = AutomationClip(
        target="trim_db",
        lane=AutomationLane.from_pairs([(0.0, -3.0), (4.0, 0.0)]),
        start_beat=0.0,
        length_beats=4.0,
    )
    unbaked_auto = AutomationClip(
        target="fader_db",
        lane=AutomationLane.from_pairs([(0.0, -6.0), (4.0, 0.0)]),
        start_beat=0.0,
        length_beats=4.0,
    )
    s.add_track(
        "lead",
        _tone_buffer(440.0, 2.0, 0.25),
        clips=[baked_auto, unbaked_auto],
        fx=FXChain().gain(-2.0),
        follow_chords=True,
    )
    s.add_modulation(
        source=LFO(rate_hz=1.0),
        target="track:lead.fx.0.gain_db",
        depth=2.0,
    )
    s.add_modulation(
        source=LFO(rate_hz=1.0),
        target="track:lead.fader_db",
        depth=1.0,
    )

    # New track copy should inherit unbaked automation clips only
    s.bounce_in_place(
        "lead", include_fx=True, target_track="lead_copy", keep_source=True
    )
    copy_autos = [
        c for c in s.tracks["lead_copy"].clips if isinstance(c, AutomationClip)
    ]
    assert len(copy_autos) == 1
    assert copy_autos[0].target == "fader_db"

    # In-place replacement prunes baked automation clips & modulations, keeps unbaked, resets follow_chords
    s.bounce_in_place("lead", include_fx=True, keep_source=False)
    assert s.tracks["lead"].follow_chords is False
    lead_autos = [c for c in s.tracks["lead"].clips if isinstance(c, AutomationClip)]
    assert [c.target for c in lead_autos] == ["fader_db"]
    playlist_autos = [
        c for c in s.playlist.clips_by_track["lead"] if isinstance(c, AutomationClip)
    ]
    assert [c.target for c in playlist_autos] == ["fader_db"]
    assert [m.target for m in s.modulations] == ["track:lead.fader_db"]


def test_freeze_tracks_topological_ordering_and_cycle_detection() -> None:
    s = Session(bpm=120, bars=1)
    s.add_track("pad", _tone_buffer(220.0, 2.0, 0.3), fx=FXChain().gain(0.0))
    s.add_track("kick", _tone_buffer(60.0, 2.0, 0.5))
    s.add_modulation(
        source=EnvelopeFollower(),
        target="track:pad.fx.0.gain_db",
        depth=-6.0,
        trigger="kick",
    )

    # Caller passes dependent 'pad' before trigger 'kick'; topological sort should succeed
    frozen = s.freeze_tracks(["pad", "kick"], mode="pre_fader")
    assert [t.name for t in frozen] == ["pad", "kick"]
    assert s.tracks["kick"].is_frozen
    assert s.tracks["pad"].is_frozen

    # Refreshing after timeline change should also sort topologically
    s.bars = 2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._ensure_frozen_tracks_fresh()
    assert len(w) == 2
    assert s.tracks["pad"].freeze_state is not None
    assert s.tracks["pad"].freeze_state.num_samples == s.total_samples

    # External unfrozen trigger raises descriptive ValueError
    s.unfreeze_tracks()
    with pytest.raises(ValueError, match="unfrozen external track"):
        s.freeze_tracks(["pad"], mode="pre_fader")

    # Cycle detection raises descriptive ValueError
    s.tracks["kick"].fx = FXChain().gain(0.0)
    s.add_modulation(
        source=EnvelopeFollower(),
        target="track:kick.fx.0.gain_db",
        depth=-3.0,
        trigger="pad",
    )
    with pytest.raises(ValueError, match="cyclic pre-fader trigger dependency"):
        s.freeze_tracks(["pad", "kick"], mode="pre_fader")
