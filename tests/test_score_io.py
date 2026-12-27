"""Tests for pure-Python MusicXML (.musicxml, .mxl) and ABC (.abc) score I/O."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_io import MidiData
from vibewhl.core.pattern import Pattern
from vibewhl.core.score_io import (
    ScoreData,
    export_abc,
    export_musicxml,
    export_score,
    import_abc,
    import_musicxml,
    import_score,
    parse_abc,
    parse_musicxml,
)
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.theory.harmony import Key
from vibewhl.theory.meter import MeterChange, MeterMap


def _build_rich_score() -> ScoreData:
    """Multi-part score with chords, rests, barline ties, tempo change, key change, and MeterMap."""
    meter_map = MeterMap(
        changes=(
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=1, numerator=3, denominator=4),
        )
    )
    # Bar 0: beats 0..4 (4/4), Bar 1: beats 4..7 (3/4)
    melody = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=90),  # C4
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=90),  # E4
        # Rest at beat 2..3
        # Note tied across barline from beat 3.0 to 5.0 (duration 2.0)
        NoteEvent(pitch=67, start_beat=3.0, duration_beats=2.0, velocity=90),  # G4
        NoteEvent(pitch=72, start_beat=5.0, duration_beats=2.0, velocity=90),  # C5
    ]
    chords = [
        # C major chord stack at beat 0..2
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=2.0, velocity=85),
        NoteEvent(pitch=52, start_beat=0.0, duration_beats=2.0, velocity=85),
        NoteEvent(pitch=55, start_beat=0.0, duration_beats=2.0, velocity=85),
        # G major chord stack at beat 4..7
        NoteEvent(pitch=43, start_beat=4.0, duration_beats=3.0, velocity=85),
        NoteEvent(pitch=47, start_beat=4.0, duration_beats=3.0, velocity=85),
        NoteEvent(pitch=50, start_beat=4.0, duration_beats=3.0, velocity=85),
    ]
    return ScoreData(
        parts={"Melody": melody, "Chords": chords},
        bpm=112.0,
        beats_per_bar=4,
        tempo_points=[(0.0, 112.0), (4.0, 112.0), (4.0, 136.0)],
        key_signatures=[(0.0, Key("G", "major")), (4.0, Key("D", "minor"))],
        meter_map=meter_map,
        title="Test Etude",
        composer="Vibe Composer",
    )


def test_musicxml_roundtrip_parts_ties_chords_key_tempo_meter(tmp_path: Path) -> None:
    src = _build_rich_score()
    xml_path = tmp_path / "etude.musicxml"

    exp_report = export_musicxml(src, xml_path)
    assert isinstance(exp_report, InterchangeReport)
    assert exp_report.format == "musicxml"
    assert exp_report.direction == "export"
    assert xml_path.is_file()

    # Ensure barline tie was actually emitted in MusicXML
    xml_text = xml_path.read_text(encoding="utf-8")
    assert '<tie type="start"' in xml_text
    assert '<tie type="stop"' in xml_text
    assert "<chord" in xml_text
    assert "<rest" in xml_text

    imported, imp_report = import_musicxml(xml_path)
    assert isinstance(imp_report, InterchangeReport)
    assert imp_report.format == "musicxml"
    assert imp_report.direction == "import"
    assert imported.title == "Test Etude"
    assert imported.composer == "Vibe Composer"
    assert imported.bpm == pytest.approx(112.0, abs=0.05)
    assert set(imported.parts.keys()) == {"Melody", "Chords"}

    # Verify melody pitches, starts, and merged barline-tied duration
    mel = imported.parts["Melody"]
    assert [
        (n.pitch, round(n.start_beat, 3), round(n.duration_beats, 3)) for n in mel
    ] == [
        (60, 0.0, 1.0),
        (64, 1.0, 1.0),
        (67, 3.0, 2.0),
        (72, 5.0, 2.0),
    ]

    # Verify chord stacks preserved
    ch = imported.parts["Chords"]
    assert len(ch) == 6
    beat0_pitches = sorted(n.pitch for n in ch if abs(n.start_beat) < 1e-4)
    beat4_pitches = sorted(n.pitch for n in ch if abs(n.start_beat - 4.0) < 1e-4)
    assert beat0_pitches == [48, 52, 55]
    assert beat4_pitches == [43, 47, 50]

    # Verify Key signatures and MeterMap changes
    assert len(imported.key_signatures) >= 2
    assert imported.key_signatures[0][1] == Key("G", "major")
    assert imported.key_signatures[1][1] == Key("D", "minor")
    assert imported.meter_map is not None
    assert imported.meter_map.meter_at_bar(0).label == "4/4"
    assert imported.meter_map.meter_at_bar(1).label == "3/4"

    # Verify conversions to Timeline, MidiData, and Pattern
    tl = imported.to_timeline()
    assert isinstance(tl, Timeline)
    assert tl.bpm == pytest.approx(112.0, abs=0.05)
    assert tl.tempo_points[-1] == pytest.approx((4.0, 136.0), abs=0.1)
    # 4 beats at 112 BPM + 1 beat at 136 BPM
    expected_5beats_sec = 4.0 * (60.0 / 112.0) + 1.0 * (60.0 / 136.0)
    assert tl.beats_to_seconds(5.0) == pytest.approx(expected_5beats_sec, abs=1e-3)
    assert tl.meter_map is not None

    midi_data = imported.to_midi_data()
    assert isinstance(midi_data, MidiData)
    assert set(midi_data.tracks.keys()) == {"Melody", "Chords"}
    assert len(midi_data.key_signatures) >= 2

    patterns = imported.to_patterns()
    assert isinstance(patterns["Melody"], Pattern)
    assert len(patterns["Melody"].notes) == 4

    # Round-trip from MidiData and Pattern via unified import_score/export_score
    mxl_path = tmp_path / "from_midi.mxl"
    export_score(midi_data, mxl_path, title="From Midi")
    reloaded, _ = import_score(mxl_path)
    assert len(reloaded.parts["Melody"]) == 4


def test_mxl_compressed_roundtrip_and_container_structure(tmp_path: Path) -> None:
    src = _build_rich_score()
    mxl_path = tmp_path / "etude.mxl"

    exp_rep = export_musicxml(src, mxl_path)
    assert exp_rep.format == "mxl"
    assert zipfile.is_zipfile(mxl_path)
    with zipfile.ZipFile(mxl_path, "r") as zf:
        names = set(zf.namelist())
        assert "META-INF/container.xml" in names
        assert "score.musicxml" in names

    imported, imp_rep = import_musicxml(mxl_path)
    assert imp_rep.format == "mxl"
    assert imported.title == "Test Etude"
    assert len(imported.parts["Melody"]) == 4
    assert len(imported.parts["Chords"]) == 6
    assert imported.meter_map is not None
    assert imported.meter_map.meter_at_bar(1).label == "3/4"


def test_abc_roundtrip_parts_ties_chords_key_tempo_meter(tmp_path: Path) -> None:
    src = _build_rich_score()
    abc_path = tmp_path / "etude.abc"

    exp_rep = export_abc(src, abc_path)
    assert isinstance(exp_rep, InterchangeReport)
    assert exp_rep.format == "abc"
    assert exp_rep.direction == "export"

    imported, imp_rep = import_abc(abc_path)
    assert isinstance(imp_rep, InterchangeReport)
    assert imp_rep.format == "abc"
    assert imp_rep.direction == "import"
    assert imported.title == "Test Etude"
    assert imported.composer == "Vibe Composer"
    assert imported.bpm == pytest.approx(112.0, abs=0.1)
    assert set(imported.parts.keys()) == {"Melody", "Chords"}

    mel = imported.parts["Melody"]
    assert [
        (n.pitch, round(n.start_beat, 3), round(n.duration_beats, 3)) for n in mel
    ] == [
        (60, 0.0, 1.0),
        (64, 1.0, 1.0),
        (67, 3.0, 2.0),
        (72, 5.0, 2.0),
    ]

    ch = imported.parts["Chords"]
    beat0_pitches = sorted(n.pitch for n in ch if abs(n.start_beat) < 1e-4)
    beat4_pitches = sorted(n.pitch for n in ch if abs(n.start_beat - 4.0) < 1e-4)
    assert beat0_pitches == [48, 52, 55]
    assert beat4_pitches == [43, 47, 50]

    assert imported.key_signatures[0][1] == Key("G", "major")
    assert any(k == Key("D", "minor") for _, k in imported.key_signatures)
    assert imported.meter_map is not None
    assert imported.meter_map.meter_at_bar(0).label == "4/4"
    assert imported.meter_map.meter_at_bar(1).label == "3/4"


def test_unsupported_markings_logged_in_interchange_report() -> None:
    # MusicXML with slurs, trills, grace note, lyric, and page layout tags
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <defaults><scaling><millimeters>7</millimeters></scaling></defaults>
  <credit><credit-words>Page 1</credit-words></credit>
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <print new-system="yes"/>
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note>
        <grace/>
        <pitch><step>D</step><octave>4</octave></pitch>
      </note>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations>
          <slur type="start"/>
          <ornaments><trill-mark/></ornaments>
          <articulations><staccato/></articulations>
        </notations>
        <lyric><text>La</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations><slur type="stop"/></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    score, report = parse_musicxml(xml)
    assert len(score.parts["Violin"]) == 2
    assert not report.is_lossless
    dropped_items = {issue.item for issue in report.dropped}
    approx_items = {issue.item for issue in report.approximated}
    assert "<slur>" in dropped_items
    assert "<trill-mark>" in dropped_items
    assert "<grace>" in dropped_items
    assert "<lyric>" not in dropped_items
    assert any(ly.get("text") == "La" for ly in score.lyrics)
    assert "<defaults>" in dropped_items
    assert "<print>" in dropped_items
    assert "<articulations>" in approx_items

    # ABC with slurs, trills, grace notes, lyrics, guitar chords, and repeat barlines
    abc = """X:1
T:Ornamented Tune
M:4/4
L:1/4
Q:1/4=120
K:C
|: "C"{g}!trill!(C D) ~E F :|
w: la la la la
"""
    abc_score, abc_report = parse_abc(abc)
    assert len(abc_score.parts["1"]) == 4
    assert not abc_report.is_lossless
    abc_dropped = {issue.item for issue in abc_report.dropped}
    abc_approx = {issue.item for issue in abc_report.approximated}
    assert "slur" in abc_dropped
    assert "!trill!" in abc_dropped
    assert "grace_notes" in abc_dropped
    assert "w:" not in abc_dropped
    assert [ly["text"] for ly in abc_score.lyrics] == ["la", "la", "la", "la"]
    assert "guitar_chords" in abc_dropped
    assert "|:" in abc_approx or ":|" in abc_approx


def test_mxl_security_limits_and_malformed_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl.core import score_io

    # 1. Not a valid ZIP
    bad_zip = tmp_path / "not_a_zip.mxl"
    bad_zip.write_bytes(b"plain text not a zip")
    with pytest.raises(ValueError, match="Invalid or unreadable"):
        import_musicxml(bad_zip)

    # 2. Path traversal in archive member
    trav_zip = tmp_path / "traversal.mxl"
    with zipfile.ZipFile(trav_zip, "w") as zf:
        zf.writestr("../evil.xml", b"<score-partwise/>")
    with pytest.raises(ValueError, match="Directory traversal"):
        import_musicxml(trav_zip)

    # 3. Absolute path in archive member
    abs_zip = tmp_path / "absolute.mxl"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr("/etc/passwd", b"root:x:0:0")
    with pytest.raises(ValueError, match="Absolute"):
        import_musicxml(abs_zip)

    # 4. Path traversal inside container.xml rootfile full-path
    bad_root = tmp_path / "bad_root.mxl"
    with zipfile.ZipFile(bad_root, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="../../escape.musicxml"/></rootfiles></container>',
        )
    with pytest.raises(ValueError, match="Directory traversal"):
        import_musicxml(bad_root)

    # 5. XML <!ENTITY bomb rejected
    entity_zip = tmp_path / "entity.mxl"
    with zipfile.ZipFile(entity_zip, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>',
        )
        zf.writestr(
            "score.musicxml",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY lol "lol">]><score-partwise/>',
        )
    with pytest.raises(ValueError, match="Disallowed XML"):
        import_musicxml(entity_zip)

    # 5b. BOM-less UTF-16-BE, UTF-16-LE, UTF-16 with BOM, and UTF-8 internal DTD entities rejected
    entity_xml = (
        '<?xml version="1.0" encoding="{enc}"?>\n'
        "<!DOCTYPE score-partwise [\n"
        '  <!ENTITY marker "INERT_ENTITY_EXPANDED">\n'
        "]>\n"
        '<score-partwise version="3.1">\n'
        "  <work><work-title>&marker;</work-title></work>\n"
        '  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>\n'
        '  <part id="P1"><measure number="1"/></part>\n'
        "</score-partwise>\n"
    )
    for enc_label, py_enc in (
        ("UTF-16BE", "utf-16-be"),
        ("UTF-16LE", "utf-16-le"),
        ("UTF-16", "utf-16"),
        ("UTF-8", "utf-8"),
    ):
        payload = entity_xml.format(enc=enc_label).encode(py_enc)
        sample_path = tmp_path / f"entity_{py_enc}.musicxml"
        sample_path.write_bytes(payload)
        with pytest.raises(ValueError, match="Disallowed XML"):
            score_io.import_score(sample_path)
        with pytest.raises(ValueError, match="Disallowed XML"):
            import_musicxml(sample_path)
    with pytest.raises(ValueError, match="Disallowed XML"):
        parse_musicxml(entity_xml.format(enc="UTF-8"))

    # 5c. .mxl META-INF/container.xml with BOM-less UTF-16-BE internal DTD rejected
    bad_container_zip = tmp_path / "bad_container.mxl"
    bad_container_xml = (
        '<?xml version="1.0" encoding="UTF-16BE"?>'
        '<!DOCTYPE container [<!ENTITY x "y">]>'
        '<container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>'
    ).encode("utf-16-be")
    with zipfile.ZipFile(bad_container_zip, "w") as zf:
        zf.writestr("META-INF/container.xml", bad_container_xml)
        zf.writestr("score.musicxml", "<score-partwise/>")
    with pytest.raises(ValueError, match="Disallowed XML"):
        import_musicxml(bad_container_zip)

    # 6. Member count limit exceeded
    monkeypatch.setattr(score_io, "_MAX_MXL_MEMBERS", 3)
    many_zip = tmp_path / "many.mxl"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for i in range(5):
            zf.writestr(f"file_{i}.txt", b"x")
    with pytest.raises(ValueError, match="maximum member count"):
        import_musicxml(many_zip)

    # 7. Uncompressed byte size limit exceeded (zip bomb protection)
    monkeypatch.setattr(score_io, "_MAX_MXL_MEMBERS", 2048)
    monkeypatch.setattr(score_io, "_MAX_MXL_ENTRY_BYTES", 512)
    big_zip = tmp_path / "big.mxl"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>',
        )
        zf.writestr(
            "score.musicxml", b"<score-partwise>" + b"A" * 4096 + b"</score-partwise>"
        )
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        import_musicxml(big_zip)


def test_musicxml_transpose_sounding_and_written_pitch() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Bb Trumpet</part-name></score-part>
    <score-part id="P2"><part-name>Contrabass</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <transpose>
          <diatonic>-1</diatonic>
          <chromatic>-2</chromatic>
        </transpose>
      </attributes>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>1</duration>
      </note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <transpose>
          <chromatic>0</chromatic>
          <octave-change>-1</octave-change>
        </transpose>
      </attributes>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>1</duration>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    sounding, report = parse_musicxml(xml, sounding_pitch=True)
    assert sounding.is_sounding_pitch is True
    assert (
        sounding.parts["Bb Trumpet"][0].pitch == 58
    )  # written C4 (60) -> sounding Bb3 (58)
    assert (
        sounding.parts["Contrabass"][0].pitch == 36
    )  # written C3 (48) -> sounding C2 (36)
    assert sounding.part_transpositions["Bb Trumpet"]["chromatic"] == -2
    assert sounding.part_transpositions["Contrabass"]["octave_change"] == -1
    assert any("transpose:Bb Trumpet" in entry for entry in report.converted)

    written_from_sounding = sounding.to_written_pitch()
    assert written_from_sounding.is_sounding_pitch is False
    assert written_from_sounding.parts["Bb Trumpet"][0].pitch == 60
    assert written_from_sounding.parts["Contrabass"][0].pitch == 48

    back_to_sounding = written_from_sounding.to_sounding_pitch()
    assert back_to_sounding.is_sounding_pitch is True
    assert back_to_sounding.parts["Bb Trumpet"][0].pitch == 58
    assert back_to_sounding.parts["Contrabass"][0].pitch == 36

    written_direct, _ = parse_musicxml(xml, sounding_pitch=False)
    assert written_direct.is_sounding_pitch is False
    assert written_direct.parts["Bb Trumpet"][0].pitch == 60
    assert written_direct.to_sounding_pitch().parts["Bb Trumpet"][0].pitch == 58


def test_lyrics_roundtrip_and_repeat_unrolling() -> None:
    from vibewhl.core.score_io import ScoreData, format_abc, format_musicxml
    from vibewhl.core.timeline import NoteEvent

    score = ScoreData(
        parts={
            "Vocal": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=90),
                NoteEvent(pitch=62, start_beat=1.0, duration_beats=1.0, velocity=90),
                NoteEvent(pitch=64, start_beat=2.0, duration_beats=2.0, velocity=90),
            ]
        },
        bpm=120.0,
        beats_per_bar=4,
        repeats=[{"start_beat": 0.0, "end_beat": 4.0, "times": 2}],
        lyrics=[
            {
                "beat": 0.0,
                "text": "Hel",
                "part": "Vocal",
                "verse": 1,
                "syllabic": "begin",
            },
            {"beat": 1.0, "text": "lo", "part": "Vocal", "verse": 1, "syllabic": "end"},
            {
                "beat": 2.0,
                "text": "world",
                "part": "Vocal",
                "verse": 1,
                "syllabic": "single",
            },
        ],
    )

    # MusicXML round-trip preserves lyrics
    mxml, _ = format_musicxml(score)
    assert "<lyric" in mxml
    parsed_mxml, _ = parse_musicxml(mxml)
    assert [ly["text"] for ly in parsed_mxml.lyrics] == ["Hel", "lo", "world"]

    # ABC round-trip preserves lyrics
    abc_text, _ = format_abc(score)
    assert "w:" in abc_text
    parsed_abc, _ = parse_abc(abc_text)
    assert [ly["text"] for ly in parsed_abc.lyrics] == ["Hel", "lo", "world"]

    # Repeat unrolling duplicates and shifts lyrics
    unrolled = score.unroll_repeats()
    assert len(unrolled.lyrics) == 6
    beats = sorted(float(ly["beat"]) for ly in unrolled.lyrics)
    assert beats == [0.0, 1.0, 2.0, 4.0, 5.0, 6.0]


def test_musescore_mscx_and_mscz_import_and_security(tmp_path: Path) -> None:
    from vibewhl.core import import_musescore, import_score, parse_musescore

    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <metaTag name="workTitle">Muse Demo</metaTag>
    <metaTag name="composer">Test Composer</metaTag>
    <Part id="1">
      <Staff id="1"/>
      <trackName>Piano</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <KeySig><accidental>0</accidental></KeySig>
          <Tempo><tempo>2.0</tempo></Tempo>
          <Chord>
            <durationType>quarter</durationType>
            <Lyrics><text>Do</text></Lyrics>
            <Note><pitch>60</pitch></Note>
          </Chord>
          <Chord>
            <durationType>quarter</durationType>
            <Lyrics><text>Re</text></Lyrics>
            <Note><pitch>62</pitch></Note>
          </Chord>
          <Rest><durationType>half</durationType></Rest>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
    score, report = parse_musescore(mscx)
    assert report.format == "mscx"
    assert score.title == "Muse Demo"
    assert score.composer == "Test Composer"
    assert score.bpm == pytest.approx(120.0)
    assert "Piano" in score.parts
    assert [n.pitch for n in score.parts["Piano"]] == [60, 62]
    assert [ly["text"] for ly in score.lyrics] == ["Do", "Re"]

    # .mscx file via import_score
    mscx_path = tmp_path / "demo.mscx"
    mscx_path.write_text(mscx, encoding="utf-8")
    s_mscx, r_mscx = import_score(mscx_path)
    assert r_mscx.format == "mscx"
    assert [n.pitch for n in s_mscx.parts["Piano"]] == [60, 62]

    # .mscz ZIP archive via import_musescore and import_score
    mscz_path = tmp_path / "demo.mscz"
    with zipfile.ZipFile(mscz_path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="score.mscx"/></rootfiles></container>',
        )
        zf.writestr("score.mscx", mscx)
    s_mscz, r_mscz = import_musescore(mscz_path)
    assert r_mscz.format == "mscz"
    assert [n.pitch for n in s_mscz.parts["Piano"]] == [60, 62]
    s_auto, _ = import_score(mscz_path)
    assert len(s_auto.parts["Piano"]) == 2

    # Security: path traversal in .mscz rejected
    evil_mscz = tmp_path / "evil.mscz"
    with zipfile.ZipFile(evil_mscz, "w") as zf:
        zf.writestr("../escape.mscx", mscx)
    with pytest.raises(ValueError, match="Directory traversal"):
        import_musescore(evil_mscz)

    # Security: DOCTYPE / XXE rejected
    xxe_mscx = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "y">]><museScore/>'
    with pytest.raises(ValueError, match="Disallowed XML"):
        parse_musescore(xxe_mscx)


def test_uncompressed_score_importers_enforce_16mib_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 Task 5: uncompressed score importers cap reads at 16 MiB without full OOM read."""
    import tracemalloc

    from vibewhl.core import (
        import_abc,
        import_lilypond,
        import_musescore,
        parse_lilypond,
        score_io,
    )
    from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

    oversized_bytes = score_io._MAX_XML_BYTES + 4096

    for ext, fn in (
        (".musicxml", import_musicxml),
        (".xml", import_musicxml),
        (".mscx", import_musescore),
        (".abc", import_abc),
        (".ly", import_lilypond),
    ):
        big_file = tmp_path / f"huge{ext}"
        with big_file.open("wb") as fh:
            fh.truncate(oversized_bytes)

        tracemalloc.start()
        try:
            with pytest.raises(ParameterValidationError, match="exceed"):
                fn(big_file)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # Must reject before reading > 17 MiB into Python heap
        assert peak < 17 * 1024 * 1024

    # Oversized in-memory text in parse_abc and parse_lilypond rejected
    monkeypatch.setattr(score_io, "_MAX_XML_BYTES", 256)
    with pytest.raises(ParameterValidationError, match="exceed"):
        parse_abc("X:1\n" + "C" * 512)
    with pytest.raises(ParameterValidationError, match="exceed"):
        parse_lilypond("{ " + "c4 " * 200 + "}")

    # Missing .ly file raises AssetNotFoundError
    with pytest.raises(AssetNotFoundError):
        import_lilypond(tmp_path / "missing.ly")
