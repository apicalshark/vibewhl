"""Tests for vibewhl.theory (harmony, Harte notation, otaku progressions, modulations, voice leading, groove)."""

from __future__ import annotations

import itertools

import pytest

from vibewhl.core.timeline import NoteEvent
from vibewhl.theory import (
    PROGRESSION_PRESETS,
    Chord,
    Key,
    apply_groove,
    arpeggiate,
    list_progressions,
    midi_to_note,
    note_to_midi,
    shape_dynamics,
    strum_chord,
    voice_lead,
)


def test_note_midi_roundtrip() -> None:
    assert note_to_midi("C4") == 60
    assert note_to_midi("A4") == 69
    assert note_to_midi("F#3") == 54
    assert note_to_midi("Bb2") == 46
    assert midi_to_note(60) == "C4"
    assert midi_to_note(69) == "A4"
    with pytest.raises(ValueError):
        note_to_midi("H4")


def test_harte_and_extended_jpop_chord_parsing() -> None:
    # Harte shorthand (IdolSongsJp / RWC-Pop / mir_eval conventions)
    c1 = Chord.parse("C:min7")
    assert c1.root_pc == 0 and c1.intervals == (0, 3, 7, 10)
    c2 = Chord.parse("F#:hdim7")
    assert c2.root_pc == 6 and c2.intervals == (0, 3, 6, 10)
    c3 = Chord.parse("G:sus4(b7)")
    assert c3.root_pc == 7 and c3.intervals == (0, 5, 7, 10)
    c4 = Chord.parse("E:aug7")
    assert c4.root_pc == 4 and c4.intervals == (0, 4, 8, 10)
    c5 = Chord.parse("C:maj/3")
    assert c5.root_pc == 0 and c5.bass_pc == 4 and c5.is_slash
    c6 = Chord.parse("A:min/b3")
    assert c6.root_pc == 9 and c6.bass_pc == 0
    assert Chord.from_harte("N") is None
    assert Chord.from_harte("X") is None
    assert Chord.from_harte("D:minmaj7").intervals == (0, 3, 7, 11)  # type: ignore[union-attr]

    # Extended J-Pop / Vocaloid / Future Bass chords & Unicode symbols
    assert Chord.parse("G7(b9)").intervals == (0, 4, 7, 10, 13)
    assert Chord.parse("G9sus4").intervals == (0, 5, 7, 10, 14)
    assert Chord.parse("G13sus4").intervals == (0, 5, 7, 10, 14, 21)
    assert Chord.parse("C6/9").intervals == (0, 4, 7, 9, 14)
    assert Chord.parse("B♭△7").root_pc == 10
    assert Chord.parse("B♭△7").intervals == (0, 4, 7, 11)


def test_key_and_roman_progression_and_slash_disambiguation() -> None:
    k = Key("D", "minor")
    prog = k.progression("i - bVI - bIII - bVII")
    assert [c.symbol for c in prog] == ["Dm", "A#", "F", "C"]

    c_maj = Key("C", "major")
    # Secondary dominants & applied chords
    sec = c_maj.chord_from_roman("V7/vi")
    assert sec.root_pc == 4 and sec.quality == "7"  # E7
    sec_ii = c_maj.chord_from_roman("ii7/IV")
    assert sec_ii.root_pc == 7 and sec_ii.quality == "m7"  # Gm7

    # Slash / on-chords must NOT be misparsed as secondary dominants
    iv_on_v = c_maj.chord_from_roman("IV/V")
    assert iv_on_v.root_pc == 5 and iv_on_v.bass_pc == 7  # F/G (G9sus4)
    i_on_iii = c_maj.chord_from_roman("I/III")
    assert i_on_iii.root_pc == 0 and i_on_iii.bass_pc == 4  # C/E
    v_on_vii = c_maj.chord_from_roman("V/VII")
    assert v_on_vii.root_pc == 7 and v_on_vii.bass_pc == 11  # G/B
    v7_inv3 = c_maj.chord_from_roman("V7/4")
    assert v7_inv3.root_pc == 7 and v7_inv3.bass_pc == 5  # G7/F
    direct_slash = c_maj.chord_from_roman("Fmaj7/G")
    assert direct_slash.root_pc == 5 and direct_slash.bass_pc == 7

    # Passing diminished & half-diminished in Roman numerals
    pdim = c_maj.chord_from_roman("#vdim7")
    assert pdim.root_pc == 8 and pdim.quality == "dim7"  # G#dim7
    hdim = Key("A", "minor").chord_from_roman("iiø7")
    assert hdim.root_pc == 11 and hdim.quality == "m7b5"  # Bm7b5


def test_all_otaku_progression_presets_and_modulations() -> None:
    assert len(PROGRESSION_PRESETS) >= 20
    assert "royal_road" in list_progressions("jpop_anime")
    assert "touhou_zun" in list_progressions("touhou_doujin")

    c_maj = Key("C", "major")
    a_min = Key("A", "minor")
    for name, preset in PROGRESSION_PRESETS.items():
        key = a_min if preset.mode == "minor" else c_maj
        chords = key.named_progression(name)
        assert len(chords) == len(preset.romans), name
        assert all(isinstance(c, Chord) for c in chords)

    # Modulations (Li 2026 PR/RP + Last-Sabi truck-driver + relative/parallel)
    assert c_maj.modulate("truck_driver") == Key("C#", "major")
    assert c_maj.modulate("whole_step_up") == Key("D", "major")
    assert c_maj.modulate("pr") == Key("D#", "major")
    assert c_maj.modulate("rp") == Key("A", "major")
    assert c_maj.modulate("relative") == Key("A", "minor")
    assert a_min.modulate("relative") == Key("C", "major")
    assert c_maj.modulate("parallel") == Key("C", "minor")

    pivots, tgt = c_maj.modulation_pivot("pr")
    assert tgt == Key("D#", "major")
    assert [p.root_pc for p in pivots] == [8, 10]  # Ab -> Bb into Eb


def test_voice_leading_minimizes_motion_and_respects_register() -> None:
    k = Key("E", "major")
    chords = k.progression("I - V - vi - IV - bVI - bVII - I")
    voicings = voice_lead(chords, register=(52, 76), voices=4)
    assert len(voicings) == len(chords)
    for v in voicings:
        assert len(v) == 4
        assert all(52 <= n <= 76 for n in v)
        assert v == sorted(v)
    for prev, nxt in itertools.pairwise(voicings):
        avg_motion = sum(abs(a - b) for a, b in zip(prev, nxt, strict=True)) / len(prev)
        assert avg_motion <= 4.0

    # Anime piano & supersaw styles preserve slash bass and low-interval clarity
    canon = Key("C", "major").named_progression("canon_slash")
    piano_v = voice_lead(canon, register=(52, 76), voices=4, style="anime_piano")
    assert len(piano_v) == len(canon)
    for ch, v in zip(canon, piano_v, strict=True):
        assert v[0] % 12 == ch.bass_pc
        assert v[1] - v[0] >= 7  # clean separation above bass


def test_chord_slash_and_open_voicing() -> None:
    c = Chord.parse("D/F#")
    assert c.root_pc == 2
    assert c.bass_pc == 6
    assert c.bass_note(octave=2) == 42  # F#2
    closed = c.voicing(octave=4, spread=False)
    opened = c.voicing(octave=4, spread=True)
    assert opened[-1] > closed[-1]


def test_groove_strum_arp_and_dynamics() -> None:
    ch = Chord.parse("Cmaj7").voicing(octave=4)
    strummed = strum_chord(ch, start_beat=0.0, duration_beats=2.0, spread_beats=0.08)
    assert len(strummed) == 4
    assert strummed[0].start_beat == pytest.approx(0.0)
    assert strummed[-1].start_beat == pytest.approx(0.08)

    arp = arpeggiate(
        ch, start_beat=0.0, total_beats=2.0, step_beats=0.25, pattern="updown"
    )
    assert len(arp) == 8

    grooved = apply_groove(arp, "mpc_swing", seed=7)
    assert len(grooved) == 8
    assert grooved[1].start_beat > arp[1].start_beat

    flat = [
        NoteEvent(pitch=60, start_beat=float(i), duration_beats=0.5, velocity=80)
        for i in range(4)
    ]
    cresc = shape_dynamics(
        flat, start_beat=0.0, end_beat=3.0, start_scale=0.6, end_scale=1.25
    )
    assert cresc[-1].velocity > cresc[0].velocity


def test_reharmonization_japanese_scales_and_modal_interchange() -> None:
    from vibewhl.theory import (
        SCALES,
        blackadder_chord,
        insert_passing_diminished,
        tritone_substitute,
    )

    for scale_name in (
        "insen",
        "iwato",
        "ryukyu",
        "lydian_dominant",
        "altered",
        "half_whole_dim",
    ):
        assert scale_name in SCALES

    # Tritone substitution: G7 -> C#7 (Db7)
    sub = tritone_substitute("G7")
    assert sub.root_pc == 1 and sub.quality == "7"

    # Passing diminished insertion between whole-step roots
    c_maj = Key("C", "major")
    reharm = insert_passing_diminished(c_maj.progression("IV - V - vi"))
    assert [c.root_pc for c, _ in reharm] == [5, 6, 7, 8, 9]
    assert reharm[1][0].quality == "dim7" and reharm[3][0].quality == "dim7"
    assert sum(w for _, w in reharm) == pytest.approx(3.0)

    # Blackadder chord & modal interchange
    ba = blackadder_chord(c_maj)
    assert ba.root_pc == 8 and ba.intervals == (0, 4, 8, 10)  # G#aug7 / Ab7#5
    borrowed = c_maj.modal_interchange_chords()
    assert "iv7" in borrowed and "bVI" in borrowed and "blackadder" in borrowed


def test_otaku_grooves_and_accompaniment_generators() -> None:
    from vibewhl.theory import (
        GROOVE_PRESETS,
        anime_piano_comp,
        jrock_strum_16th,
        octave_bass,
    )

    for g in ("jcore_quantized", "shibuya_bounce", "eurobeat_drive"):
        assert g in GROOVE_PRESETS

    bass = octave_bass(36, start_beat=0.0, duration_beats=4.0, step_beats=0.5)
    assert len(bass) == 8
    assert bass[0].pitch == 36 and bass[1].pitch == 48

    voicing = Chord.parse("Fmaj7").voicing(octave=4)
    sync_comp = anime_piano_comp(
        voicing, start_beat=0.0, duration_beats=4.0, pattern="syncopated"
    )
    assert len(sync_comp) == 3 * len(voicing)
    drive_comp = anime_piano_comp(
        voicing, start_beat=0.0, duration_beats=4.0, pattern="driving_8ths"
    )
    assert len(drive_comp) == 8 * len(voicing)

    guitar = jrock_strum_16th(voicing, start_beat=0.0, duration_beats=4.0)
    assert len(guitar) == 9 * len(voicing)


def test_harte_lab_import_and_anime_song_structure() -> None:
    from vibewhl.core.playlist import ChordLane, build_anime_structure

    lab_text = """
    0.00 1.00 N
    1.00 2.00 F:maj7
    2.00 3.00 G:sus4(b7)
    3.00 4.00 E:min7
    4.00 5.00 A:min7
    """
    lane = ChordLane.from_harte_lab(lab_text, bpm=120.0)
    assert len(lane) == 4
    assert lane.chord_at(2.5) is not None and lane.chord_at(2.5).root_pc == 5  # Fmaj7
    assert lane.chord_at(4.5) is not None and lane.chord_at(4.5).intervals == (
        0,
        5,
        7,
        10,
    )  # G7sus4

    sections_tv, chords_tv = build_anime_structure(
        Key("C", "major"), form="tv_size", modulation="pr"
    )
    assert [s.name for s in sections_tv] == [
        "intro",
        "a_melo",
        "b_melo",
        "sabi",
        "outro",
    ]
    assert len(chords_tv) == 48  # 4 + 16 + 8 + 16 + 4 bars @ 1 chord/bar

    sections_full, chords_full = build_anime_structure(
        Key("C", "major"), form="full", modulation="pr"
    )
    assert "ochisabi" in sections_full and "last_sabi" in sections_full
    assert len(chords_full) == 116


def test_harmony_lookup_and_parse_error_hints() -> None:
    from vibewhl.theory.harmony import pitch_class

    with pytest.raises(ValueError, match=r"Invalid note name: 'H4'.*'C4'"):
        note_to_midi("H4")

    with pytest.raises(ValueError, match=r"Unknown pitch class: 'H'.*'C'"):
        pitch_class("H")

    with pytest.raises(ValueError, match=r"Cannot parse chord symbol: '123'.*'Cmaj7'"):
        Chord.parse("123")

    with pytest.raises(
        ValueError, match=r"Unsupported chord quality 'maj77'.*Did you mean:.*'maj7'"
    ):
        Chord.parse("Cmaj77")

    with pytest.raises(
        ValueError, match=r"Cannot parse Harte chord symbol: 'C:'.*'C:maj'"
    ):
        Chord.parse("C:")

    with pytest.raises(
        ValueError,
        match=r"Unsupported Harte chord quality 'min77'.*Did you mean:.*'min7'",
    ):
        Chord.parse("C:min77")

    with pytest.raises(
        ValueError, match=r"Unsupported Harte bass degree 'b77'.*Did you mean:.*'b7'"
    ):
        Chord.parse("C:maj/b77")
