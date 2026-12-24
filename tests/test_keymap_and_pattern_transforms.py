"""Tests for KeyMap wiring (#19) and 9 immutable Pattern MIDI transform methods."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import Key, NoteEvent, Pattern, PatternClip, Session, Synth
from vibewhl.core import MidiFXChain
from vibewhl.core.midi_io import import_midi
from vibewhl.core.playlist import KeyMap, expand_pattern_clip
from vibewhl.core.timeline import CCEvent, PitchBendEvent


def _make_c_major_melody() -> Pattern:
    """8 quarter notes spanning 8 beats in C major (C4..C5)."""
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    notes = [
        NoteEvent(
            pitch=p,
            start_beat=float(i),
            duration_beats=0.5,
            velocity=90,
            fine_pitch_cents=7.5,
            pan=-0.25,
        )
        for i, p in enumerate(pitches)
    ]
    return Pattern(
        notes=notes,
        length_beats=8.0,
        cc_events=[CCEvent(controller=1, value=64, beat=1.0)],
        pitch_bends=[PitchBendEvent(semitones=1.0, beat=2.0)],
    )


def test_session_keymap_modulation_follow_key_snaps_notes_and_changes_audio(
    tmp_path: Path,
) -> None:
    pat = _make_c_major_melody()
    f_sharp_minor_pcs = {1, 2, 4, 6, 8, 9, 11}

    # Static C major reference
    sess_static = Session(bpm=120.0, bars=2)
    sess_static.playlist.key_map.add(0.0, "C", "major")
    sess_static.add_track(
        "lead",
        Synth("saw_lead"),
        clips=[PatternClip(pat, start_beat=0.0, follow_key=True)],
    )
    bundle_static = sess_static.render(tmp_path / "static", bypass_mastering=True)

    # Modulated C major -> F# minor at beat 4
    sess_mod = Session(bpm=120.0, bars=2)
    sess_mod.playlist.key_map.add(0.0, "C", "major")
    sess_mod.playlist.key_map.add(4.0, "F#", "minor")
    sess_mod.add_track(
        "lead",
        Synth("saw_lead"),
        clips=[PatternClip(pat, start_beat=0.0, follow_key=True)],
    )
    bundle_mod = sess_mod.render(tmp_path / "mod", bypass_mastering=True)

    # Verify expanded notes at beats 4..7 are all in F# minor
    expanded, _, _ = expand_pattern_clip(
        PatternClip(pat, start_beat=0.0, follow_key=True),
        key_map=sess_mod.playlist.key_map,
    )
    second_half = [n for n in expanded if 4.0 <= n.start_beat < 8.0]
    assert len(second_half) == 4
    assert all((n.pitch % 12) in f_sharp_minor_pcs for n in second_half)

    # Verify non-zero audio difference
    diff = float(np.max(np.abs(bundle_mod.mix.data - bundle_static.mix.data)))
    assert diff > 1e-3

    # Verify export_midi exports the exact same KeyMap-quantized notes
    midi_path = tmp_path / "mod.mid"
    sess_mod.export_midi(midi_path)
    loaded = import_midi(midi_path)
    midi_notes = [
        n for n in loaded.to_patterns()["lead"].notes if 3.9 <= n.start_beat < 8.0
    ]
    assert len(midi_notes) == 4
    assert all((n.pitch % 12) in f_sharp_minor_pcs for n in midi_notes)


def test_keymap_transpose_mode_and_opt_in_default_compatibility() -> None:
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=90),
            NoteEvent(pitch=60, start_beat=4.0, duration_beats=0.5, velocity=90),
        ],
        length_beats=8.0,
    )
    km = KeyMap()
    km.add(0.0, "C", "major")
    km.add(4.0, "D", "major")

    # Default follow_key=False leaves pitches unchanged
    unchanged, _, _ = expand_pattern_clip(PatternClip(pat, start_beat=0.0), key_map=km)
    assert [n.pitch for n in unchanged] == [60, 60]

    # key_mode="transpose" shifts C4 -> D4 at beat 4
    transposed, _, _ = expand_pattern_clip(
        PatternClip(pat, start_beat=0.0, follow_key=True, key_mode="transpose"),
        key_map=km,
    )
    assert [n.pitch for n in transposed] == [60, 62]


def test_midi_fx_scale_quantizer_follow_key_map_and_preset_roundtrip() -> None:
    km = KeyMap()
    km.add(0.0, "C", "major")
    km.add(4.0, "F#", "minor")
    f_sharp_minor_pcs = {1, 2, 4, 6, 8, 9, 11}
    c_major_pcs = {0, 2, 4, 5, 7, 9, 11}

    notes = [
        NoteEvent(pitch=61, start_beat=0.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch=60, start_beat=4.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch=67, start_beat=5.0, duration_beats=0.5, velocity=90),
    ]
    chain = MidiFXChain().scale_quantizer(key="C", mode="major", follow_key_map=True)

    # With key_resolver -> beat 0 snaps to C major, beats 4..5 snap to F# minor
    dyn = chain.process_notes(notes, key_resolver=km.key_at)
    assert dyn[0].pitch % 12 in c_major_pcs
    assert dyn[1].pitch % 12 in f_sharp_minor_pcs
    assert dyn[2].pitch % 12 in f_sharp_minor_pcs

    # Without key_resolver -> falls back to static C major
    fb = chain.process_notes(notes)
    assert all((n.pitch % 12) in c_major_pcs for n in fb)

    # Lossless preset round-trip
    preset = chain.to_preset("dyn_scale")
    restored = MidiFXChain.from_preset(preset)
    dyn2 = restored.process_notes(notes, key_resolver=km.key_at)
    assert [n.pitch for n in dyn2] == [n.pitch for n in dyn]


def test_pattern_nine_midi_transforms_single_and_multitrack() -> None:
    base = _make_c_major_melody()
    orig_pitches = [n.pitch for n in base.notes]
    orig_starts = [n.start_beat for n in base.notes]

    # 1. transpose_diatonic
    td = base.transpose_diatonic(2, Key("C", "major"))
    assert [n.pitch for n in td.notes] == [64, 65, 67, 69, 71, 72, 74, 76]
    assert td.notes[0].fine_pitch_cents == pytest.approx(7.5)
    assert td.notes[0].pan == pytest.approx(-0.25)

    # 2. invert (chromatic & diatonic)
    inv_chr = base.invert(axis=64)
    assert [n.pitch for n in inv_chr.notes[:3]] == [68, 66, 64]
    inv_dia = base.invert(axis=64, key="C major")
    assert all((n.pitch % 12) in {0, 2, 4, 5, 7, 9, 11} for n in inv_dia.notes)

    # 3. reverse
    rev = base.reverse(include_cc=True)
    assert rev.notes[0].start_beat == pytest.approx(0.5)
    assert rev.notes[0].pitch == 72
    assert rev.cc_events[0].beat == pytest.approx(7.0)
    assert rev.pitch_bends[0].beat == pytest.approx(6.0)

    # 4. legato
    leg = base.legato(overlap_beats=0.05)
    assert leg.notes[0].duration_beats == pytest.approx(1.05)
    leg_gap = base.legato(max_gap_beats=0.1)
    assert leg_gap.notes[0].duration_beats == pytest.approx(0.5)

    # 5. stretch
    st = base.stretch(2.0)
    assert st.length_beats == pytest.approx(16.0)
    assert st.notes[1].start_beat == pytest.approx(2.0)
    assert st.notes[1].duration_beats == pytest.approx(1.0)
    assert st.cc_events[0].beat == pytest.approx(2.0)

    # 6. time_warp (callable & breakpoints)
    tw = base.time_warp(lambda u: u * u)
    assert tw.notes[4].start_beat == pytest.approx(2.0)  # (0.5^2) * 8 = 2.0
    tw_pts = base.time_warp([(0.0, 0.0), (0.5, 0.25), (1.0, 1.0)])
    assert tw_pts.notes[4].start_beat == pytest.approx(2.0)

    # 7. strum
    chord_pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0, velocity=100),
        ]
    )
    st_up = chord_pat.strum(0.1, direction="up", velocity_curve=0.8)
    assert [round(n.start_beat, 4) for n in st_up.notes] == [0.0, 0.05, 0.1]
    assert [n.pitch for n in st_up.notes] == [60, 64, 67]
    assert st_up.notes[-1].velocity == 80

    # 8. ornament
    orn_pat = Pattern(
        notes=[NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=100)]
    )
    grace = orn_pat.ornament("grace", key="C major", step_beats=0.1)
    assert len(grace.notes) == 2
    assert grace.notes[0].pitch == 62  # D4 diatonic lower neighbor of E4
    trill = orn_pat.ornament("trill", key="C major", step_beats=0.25)
    assert len(trill.notes) == 4
    assert [n.pitch for n in trill.notes] == [64, 65, 64, 65]
    mord = orn_pat.ornament("mordent", key="C major", step_beats=0.1)
    assert [n.pitch for n in mord.notes] == [64, 65, 64]

    # 9. recombine (deterministic)
    rec1 = base.recombine("pitch", seed=123)
    rec2 = base.recombine("pitch", seed=123)
    assert [n.pitch for n in rec1.notes] == [n.pitch for n in rec2.notes]
    assert sorted(n.pitch for n in rec1.notes) == sorted(orig_pitches)

    # Multi-track pattern support & immutability
    multi = Pattern(
        tracks={
            "lead": list(base.notes[:3]),
            "bass": [
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=1.0, velocity=90)
            ],
        },
        length_beats=4.0,
    )
    multi_t = multi.transpose_diatonic(1, "C major").legato()
    assert [n.pitch for n in multi_t.tracks["lead"]] == [62, 64, 65]
    assert multi_t.tracks["bass"][0].pitch == 38
    # Original Pattern untouched
    assert [n.pitch for n in base.notes] == orig_pitches
    assert [n.start_beat for n in base.notes] == orig_starts


def test_pattern_transforms_validate_invalid_inputs() -> None:
    pat = _make_c_major_melody()
    with pytest.raises(ValueError, match="stretch"):
        pat.stretch(0.0)
    with pytest.raises(ValueError, match="strum"):
        pat.strum(-0.1)
    with pytest.raises(ValueError, match="ornament"):
        pat.ornament("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="recombine"):
        pat.recombine("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="monotonically"):
        pat.time_warp(lambda u: 1.0 - u)
