"""Wave 2 (Tasks 5–10) tests: Opus/RF64/W64, ReplayGain/R128/chapters, MIDI extras, MuseScore export, timeline interchange, and CLI parity."""

from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl.assembly.session import Session
from vibewhl.cli import app as cli_app
from vibewhl.core._m4a import _encode_m4a_frames, format_ffmetadata
from vibewhl.core._wav_chunks import (
    BwfMetadata,
    CueMarker,
    IxmlMetadata,
    SamplerLoop,
    append_wav_riff_chunks,
    read_wav_riff_chunks,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.export import (
    ChapterMarker,
    ExportConfig,
    ExportFormat,
    ExportMetadata,
    export_buffer,
    read_audio_metadata,
)
from vibewhl.core.midi_io import export_midi, import_midi
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import MarkerLane, SectionLane
from vibewhl.core.score_io import (
    ScoreData,
    export_musescore,
    export_score,
    format_musescore,
    import_musescore,
    import_score,
)
from vibewhl.core.stream import read_audio_file
from vibewhl.core.timeline import (
    AftertouchEvent,
    NoteEvent,
    NoteExpression,
    PolyAftertouchEvent,
    Timeline,
)
from vibewhl.core.timeline_interchange import (
    TimelineCue,
    apply_cues_to_lanes,
    cues_from_lanes,
    export_timeline_cues,
    import_timeline_cues,
    parse_cues_fcpxml,
)

runner = CliRunner()


def _sine_buffer(
    freq_hz: float = 440.0,
    duration_sec: float = 0.5,
    amp: float = 0.25,
) -> AudioBuffer:
    n = round(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def _write_minimal_session_script(path: Path, *, with_markers: bool = True) -> None:
    lines = [
        "from vibewhl.assembly.session import Session",
        "from vibewhl.core.buffer import AudioBuffer, SAMPLE_RATE",
        "from vibewhl.core.pattern import Pattern",
        "from vibewhl.core.timeline import NoteEvent",
        "class _DummyInst:",
        "    def render(self, notes, timeline=None, **kw):",
        "        return AudioBuffer.silence(SAMPLE_RATE)",
        "session = Session(bpm=120.0)",
        "pat = Pattern([NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96)])",
        "session.add_track('lead', instrument=_DummyInst(), pattern=pat)",
    ]
    if with_markers:
        lines += [
            "session.playlist.markers.add(0.0, 'Intro', color='#ff0000')",
            "session.playlist.markers.add(4.0, 'Drop', comment='Big hit')",
            "session.playlist.sections.add_section('Verse', 0.0, 8.0)",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Task 5: Opus, RF64, W64 export, auto-RF64 promotion, in-place ds64 chunks
# ---------------------------------------------------------------------------


def test_export_opus_rf64_w64_roundtrip(tmp_path: Path) -> None:
    buf = _sine_buffer(duration_sec=0.3)

    opus_path = tmp_path / "tone.opus"
    opus_meta = ExportMetadata(
        title="Opus Tone",
        artist="Vibewhl",
        album="Wave2",
        bpm=128.0,
        key="Am",
    )
    res_opus = export_buffer(
        buf,
        opus_path,
        config=ExportConfig(format=ExportFormat.OPUS, quality="128k"),
        metadata=opus_meta,
    )
    assert res_opus.path.exists()
    assert res_opus.format == "opus"
    tags = read_audio_metadata(opus_path)
    assert tags.get("title") == "Opus Tone"
    assert tags.get("artist") == "Vibewhl"
    decoded_opus = read_audio_file(opus_path)
    assert decoded_opus.num_samples > 0

    rf64_path = tmp_path / "tone.rf64"
    res_rf64 = export_buffer(
        buf,
        rf64_path,
        config=ExportConfig(format=ExportFormat.RF64, bit_depth=24),
    )
    assert res_rf64.path.exists()
    assert res_rf64.format == "rf64"
    assert rf64_path.read_bytes()[:4] == b"RF64"
    decoded_rf64 = read_audio_file(rf64_path)
    assert decoded_rf64.num_samples == buf.num_samples

    w64_path = tmp_path / "tone.w64"
    res_w64 = export_buffer(
        buf,
        w64_path,
        config=ExportConfig(format=ExportFormat.W64, bit_depth=24),
    )
    assert res_w64.path.exists()
    assert res_w64.format == "w64"
    decoded_w64 = read_audio_file(w64_path)
    assert decoded_w64.num_samples == buf.num_samples


def test_opus_invalid_sample_rate_rejected(tmp_path: Path) -> None:
    buf = _sine_buffer(duration_sec=0.2)
    with pytest.raises(ParameterValidationError, match="Opus"):
        export_buffer(
            buf,
            tmp_path / "bad.opus",
            config=ExportConfig(format=ExportFormat.OPUS, sample_rate=44100),
        )


def test_wav_auto_rf64_promotion_and_inplace_ds64_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vibewhl.core.export as export_mod

    # Force auto-RF64 promotion at a tiny threshold so we don't allocate 4 GiB.
    monkeypatch.setattr(export_mod, "_WAV_RF64_PROMOTION_BYTES", 1024)

    buf = _sine_buffer(duration_sec=0.2)
    out = tmp_path / "auto_promoted.wav"
    res = export_buffer(
        buf,
        out,
        config=ExportConfig(format=ExportFormat.WAV, bit_depth=24),
    )
    assert res.format == "rf64"
    raw_head = out.read_bytes()[:12]
    assert raw_head[:4] == b"RF64"
    assert raw_head[8:12] == b"WAVE"

    # Append BWF, cue, smpl, and iXML chunks in-place on the RF64 file.
    written = append_wav_riff_chunks(
        out,
        bwf=BwfMetadata(description="RF64 Master", originator="vibewhl"),
        cue_markers=[CueMarker(position_samples=1000, label="Hit 1")],
        sampler_loop=SamplerLoop(start_sample=100, end_sample=2000),
        ixml=IxmlMetadata(project="Wave2", scene="01", take="2"),
    )
    assert {"bwf", "cue_markers", "sampler_loop", "ixml"}.issubset(set(written))

    # Verify ds64 riff_size matches actual file_size - 8.
    with out.open("rb") as fh:
        magic = fh.read(4)
        riff_u32 = struct.unpack("<I", fh.read(4))[0]
        wave_id = fh.read(4)
        ds64_id = fh.read(4)
        _ds64_size = struct.unpack("<I", fh.read(4))[0]
        ds64_riff_size = struct.unpack("<Q", fh.read(8))[0]
    assert magic == b"RF64"
    assert riff_u32 == 0xFFFFFFFF
    assert wave_id == b"WAVE"
    assert ds64_id == b"ds64"
    assert ds64_riff_size == out.stat().st_size - 8

    # Streaming readback preserves all appended chunks.
    chunks = read_wav_riff_chunks(out)
    assert chunks["ds64"]["riff_size"] == out.stat().st_size - 8
    assert chunks["bext"]["description"] == "RF64 Master"
    assert chunks["cue_markers"][0]["label"] == "Hit 1"
    assert chunks["smpl"]["loops"][0]["end_sample"] == 2000
    assert chunks["ixml"]["project"] == "Wave2"

    # Soundfile can still read the audio data cleanly.
    data, sr = sf.read(str(out))
    assert sr == SAMPLE_RATE
    assert len(data) == buf.num_samples


# ---------------------------------------------------------------------------
# Task 6: ReplayGain, R128, and Chapter tags + M4A ffmetadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt", [ExportFormat.FLAC, ExportFormat.OGG, ExportFormat.OPUS, ExportFormat.MP3]
)
def test_replaygain_r128_and_chapters_across_containers(
    tmp_path: Path, fmt: ExportFormat
) -> None:
    buf = _sine_buffer(duration_sec=0.6)
    chapters = [
        ChapterMarker(start_seconds=0.0, end_seconds=0.3, title="Intro"),
        ChapterMarker(start_seconds=0.3, end_seconds=0.6, title="Chorus"),
    ]
    meta = ExportMetadata(
        title="Chaptered Track",
        artist="Tester",
        chapters=chapters,
    )
    out = tmp_path / f"rg_chap.{fmt.value}"
    res = export_buffer(
        buf,
        out,
        config=ExportConfig(format=fmt, write_replaygain=True),
        metadata=meta,
    )
    assert res.path.exists()
    tags = read_audio_metadata(out)
    assert tags.get("title") == "Chaptered Track"
    if fmt == ExportFormat.OPUS:
        # RFC 7845 specifies R128_TRACK_GAIN (Q7.8) for Opus rather than REPLAYGAIN_*.
        assert "r128_track_gain" in tags
        assert tags.get("chapter001name") == "Intro"
        assert tags.get("chapter002name") == "Chorus"
    elif fmt in (ExportFormat.FLAC, ExportFormat.OGG):
        assert "replaygain_track_gain" in tags
        assert tags["replaygain_track_gain"].endswith(" dB")
        assert "replaygain_track_peak" in tags
        assert "r128_track_gain" in tags
        assert tags.get("chapter001name") == "Intro"
        assert tags.get("chapter002name") == "Chorus"
    else:
        assert "replaygain_track_gain" in tags
        assert tags["replaygain_track_gain"].endswith(" dB")
        assert "replaygain_track_peak" in tags
        assert tags.get("chapters") == "2"


def test_m4a_format_ffmetadata_and_mux_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = format_ffmetadata(
        tags={"title": "Demo=1;2", "artist": "Vibe\\Artist"},
        chapters=[(0.0, 12.5, "Opening"), (12.5, 30.0, "Finale")],
        duration_seconds=30.0,
    )
    assert text.startswith(";FFMETADATA1\n")
    assert "title=Demo\\=1\\;2" in text
    assert "artist=Vibe\\\\Artist" in text
    assert "[CHAPTER]" in text
    assert "START=0" in text
    assert "END=12500" in text
    assert "title=Opening" in text
    assert "title=Finale" in text

    captured_cmds: list[list[str]] = []

    class _FakeCompleted:
        returncode = 0
        stderr = ""

    def _fake_run(cmd: list[str], **_kwargs: Any) -> _FakeCompleted:
        captured_cmds.append(list(cmd))
        # Touch destination file so _encode_m4a_frames succeeds
        dest = cmd[-1].removeprefix("file:")
        Path(dest).write_bytes(b"fake-m4a")
        return _FakeCompleted()

    import subprocess

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(
        "vibewhl.core._m4a.validate_m4a_export", lambda **_kw: "/usr/bin/ffmpeg"
    )

    out = tmp_path / "out.m4a"
    _encode_m4a_frames(
        np.zeros((2, 1024), dtype=np.float32),
        out,
        sample_rate=48000,
        chapters=[(0.0, 0.5, "Part 1")],
    )
    assert captured_cmds
    cmd = captured_cmds[0]
    assert "-f" in cmd and "ffmetadata" in cmd
    assert "-map_chapters" in cmd


# ---------------------------------------------------------------------------
# Task 7: MIDI export of lyrics, cue markers, aftertouch, polytouch
# ---------------------------------------------------------------------------


def test_midi_export_lyrics_cues_aftertouch_polytouch_and_dedup(tmp_path: Path) -> None:
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=2.0,
            velocity=100,
            expression=NoteExpression(pressure=[(0.5, 0.5), (1.0, 0.75)]),
        )
    ]
    out = tmp_path / "expressive.mid"
    # Explicit polytouch at beat 0.5 overlaps with NoteExpression.pressure at beat 0.5 -> must dedup!
    from vibewhl.core.interchange import InterchangeReport

    rep = InterchangeReport(format="midi", direction="export")
    res_path = export_midi(
        {"lead": notes},
        out,
        bpm=120.0,
        report=rep,
        lyrics=[(0.0, "La"), (1.0, "Li")],
        cue_markers=[(0.0, "Verse 1"), (2.0, "Chorus")],
        aftertouch_events={"lead": [AftertouchEvent(beat=0.25, value=80)]},
        polytouch_events={
            "lead": [
                PolyAftertouchEvent(beat=0.5, note=60, value=90),
                PolyAftertouchEvent(beat=1.5, note=60, value=110),
            ]
        },
    )
    assert res_path.exists()
    # Pressure-only NoteExpression should NOT be marked dropped in non-MPE mode.
    assert "lead:NoteExpression" not in rep.dropped

    mid = mido.MidiFile(str(out))
    conductor_msgs = list(mid.tracks[0])
    lyric_texts = [m.text for m in conductor_msgs if m.type == "lyrics"]
    cue_texts = [m.text for m in conductor_msgs if m.type == "cue_marker"]
    assert lyric_texts == ["La", "Li"]
    assert cue_texts == ["Verse 1", "Chorus"]

    track_msgs = list(mid.tracks[1])
    aftertouch_msgs = [m for m in track_msgs if m.type == "aftertouch"]
    assert len(aftertouch_msgs) == 1
    assert aftertouch_msgs[0].value == 80

    # Compute absolute ticks of polytouch events: should have 3 unique ticks (0.5, 1.0, 1.5), NOT 4!
    abs_tick = 0
    poly_by_tick: list[tuple[int, int, int]] = []
    for m in track_msgs:
        abs_tick += int(m.time)
        if m.type == "polytouch":
            poly_by_tick.append((abs_tick, int(m.note), int(m.value)))
    assert len(poly_by_tick) == 3
    # Explicit polytouch_events wins at beat 0.5 (value=90 rather than int(0.5*127)=63).
    assert poly_by_tick[0][2] == 90

    # Round-trip import_midi
    imported = import_midi(out)
    assert len(imported.tracks["lead"]) == 1
    assert len(imported.aftertouch_events.get("lead", [])) == 1
    assert len(imported.polytouch_events.get("lead", [])) == 3


def test_session_export_midi_forwards_wave2_kwargs(tmp_path: Path) -> None:
    class _DummyInst:
        def render(self, notes: Any, timeline: Any = None, **kw: Any) -> AudioBuffer:
            return AudioBuffer.silence(SAMPLE_RATE)

    session = Session(bpm=120.0)
    pat = Pattern(
        [NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=90)]
    )
    session.add_track("lead", instrument=_DummyInst(), pattern=pat)
    out = tmp_path / "sess.mid"
    res = session.export_midi(
        out,
        lyrics=[(0.0, "Hello")],
        cue_markers=[(0.0, "Start")],
        aftertouch_events={"lead": [AftertouchEvent(beat=0.5, value=64)]},
        polytouch_events={"lead": [PolyAftertouchEvent(beat=0.5, note=64, value=70)]},
    )
    assert res.path.exists()
    mid = mido.MidiFile(str(out))
    assert any(m.type == "lyrics" and m.text == "Hello" for m in mid.tracks[0])
    assert any(m.type == "cue_marker" and m.text == "Start" for m in mid.tracks[0])


# ---------------------------------------------------------------------------
# Task 8: Pure-Python MuseScore (.mscx / .mscz) export
# ---------------------------------------------------------------------------


def test_musescore_export_mscx_and_mscz_roundtrip(tmp_path: Path) -> None:
    score = ScoreData(
        title="Wave2 Etude",
        composer="Vibewhl",
        bpm=120.0,
        parts={
            "Piano": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96),
                NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=92),
                NoteEvent(pitch=67, start_beat=2.0, duration_beats=2.0, velocity=100),
            ]
        },
        lyrics=[
            {"beat": 0.0, "text": "Do", "part": "Piano"},
            {"beat": 1.0, "text": "Mi", "part": "Piano"},
        ],
    )

    xml_text, fmt_rep = format_musescore(score)
    assert fmt_rep.direction == "export"
    root = ET.fromstring(xml_text)
    assert root.tag == "museScore"

    mscx_path = tmp_path / "etude.mscx"
    rep_x = export_musescore(score, mscx_path)
    assert mscx_path.exists()
    assert rep_x.format in {"mscx", "musescore"}

    mscz_path = tmp_path / "etude.mscz"
    rep_z = export_score(score, mscz_path)
    assert mscz_path.exists()
    assert rep_z.format in {"mscz", "musescore"}

    with zipfile.ZipFile(mscz_path, "r") as zf:
        names = set(zf.namelist())
        assert "META-INF/container.xml" in names
        container_root = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfiles = container_root.findall(".//rootfile")
        assert rootfiles
        full_path = rootfiles[0].attrib["full-path"]
        assert full_path in names
        assert ET.fromstring(zf.read(full_path)).tag == "museScore"

    reimported, _in_rep = import_musescore(mscz_path)
    assert reimported.title == "Wave2 Etude"
    assert len(reimported.parts["Piano"]) == 3
    assert [n.pitch for n in reimported.parts["Piano"]] == [60, 64, 67]

    reimported2, _ = import_score(mscx_path)
    assert len(reimported2.parts["Piano"]) == 3


# ---------------------------------------------------------------------------
# Task 9: Pure-Python Timeline Interchange (CSV, EDL, FCPXML, SRT, WebVTT)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".csv", ".edl", ".fcpxml", ".srt", ".vtt"])
def test_timeline_interchange_roundtrip_all_formats(tmp_path: Path, ext: str) -> None:
    cues = [
        TimelineCue(
            label="Intro",
            start_seconds=0.0,
            end_seconds=4.0,
            kind="section",
            color="#ff0000",
            notes="Opening",
        ),
        TimelineCue(
            label="Drop",
            start_seconds=4.0,
            end_seconds=8.5,
            kind="marker",
            notes="Beat drop",
        ),
    ]
    out = tmp_path / f"cues{ext}"
    exp_rep = export_timeline_cues(cues, out, fps=24.0, title="Wave2")
    assert out.exists()
    assert exp_rep.direction == "export"

    parsed, imp_rep = import_timeline_cues(out, fps=24.0)
    assert imp_rep.direction == "import"
    assert len(parsed) == 2
    assert parsed[0].label == "Intro"
    assert parsed[1].label == "Drop"
    assert abs(parsed[0].start_seconds - 0.0) < 0.05
    assert abs(parsed[1].start_seconds - 4.0) < 0.05


def test_timeline_cues_lanes_and_session_helpers(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    ml = MarkerLane()
    ml.add(2.0, "Hit", color="#00ff00", comment="Snare")
    sl = SectionLane()
    sl.add_section("Chorus", 4.0, 8.0)

    cues = cues_from_lanes(tl, markers=ml, sections=sl)
    assert len(cues) == 2

    ml2 = MarkerLane()
    sl2 = SectionLane()
    apply_cues_to_lanes(cues, tl, markers=ml2, sections=sl2)
    assert len(ml2.markers) == 1
    assert ml2.markers[0].name == "Hit"
    assert len(sl2.sections) == 1
    assert sl2.sections[0].name == "Chorus"

    # Session helpers
    session = Session(bpm=120.0)
    session.playlist.markers.add(2.0, "CueA")
    session.playlist.sections.add_section("Bridge", 4.0, 4.0)
    cue_file = tmp_path / "sess_cues.fcpxml"
    session.export_cues(cue_file)
    assert cue_file.exists()

    session2 = Session(bpm=120.0)
    session2.import_cues(cue_file)
    assert (
        len(session2.playlist.markers.markers)
        + len(session2.playlist.sections.sections)
        == 2
    )


def test_fcpxml_rejects_xxe_and_billion_laughs() -> None:
    xxe_payload = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<!DOCTYPE fcpxml [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<fcpxml version="1.9"><library><event><project><sequence>'
        '<spine><marker start="0/24s" duration="1/24s" value="&xxe;"/></spine>'
        "</sequence></project></event></library></fcpxml>"
    )
    with pytest.raises(ParameterValidationError):
        parse_cues_fcpxml(xxe_payload)

    billion_laughs = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        '<fcpxml version="1.9"><library><event><project><sequence>'
        '<spine><marker start="0/24s" duration="1/24s" value="&lol2;"/></spine>'
        "</sequence></project></event></library></fcpxml>"
    )
    with pytest.raises(ParameterValidationError):
        parse_cues_fcpxml(billion_laughs)


# ---------------------------------------------------------------------------
# Task 10 & CLI parity for Tasks 5, 8, 9, 10
# ---------------------------------------------------------------------------


def test_cli_master_help_and_reference_match_eq(tmp_path: Path) -> None:
    help_res = runner.invoke(cli_app, ["master", "--help"])
    assert help_res.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.output)
    assert "ebu_r128" in help_text
    assert "atsc_a85" in help_text
    assert "broadcast" not in help_text
    assert "--reference" in help_text
    assert "--match-amount" in help_text

    src = tmp_path / "mix.wav"
    ref = tmp_path / "ref.wav"
    out = tmp_path / "mastered.wav"
    export_buffer(_sine_buffer(220.0, 0.3, 0.2), src)
    export_buffer(_sine_buffer(440.0, 0.3, 0.3), ref)

    dry = runner.invoke(
        cli_app,
        [
            "master",
            str(src),
            str(out),
            "--preset",
            "ebu_r128",
            "--reference",
            str(ref),
            "--match-amount",
            "0.6",
            "--dry-run",
            "--json",
        ],
    )
    assert dry.exit_code == 0, dry.output
    dry_data = json.loads(dry.output)
    assert dry_data["dry_run"] is True
    assert dry_data["match_amount"] == 0.6

    real = runner.invoke(
        cli_app,
        [
            "master",
            str(src),
            str(out),
            "--preset",
            "spotify",
            "--reference",
            str(ref),
            "--match-amount",
            "0.4",
            "--json",
        ],
    )
    assert real.exit_code == 0, real.output
    assert out.exists()
    real_data = json.loads(real.output)
    assert real_data["reference"] == str(ref)
    assert real_data["match_amount"] == 0.4


def test_cli_inspect_validate_restore_tag_cues_and_new_formats(tmp_path: Path) -> None:
    script = tmp_path / "demo_session.py"
    _write_minimal_session_script(script)

    # inspect
    ins = runner.invoke(cli_app, ["inspect", str(script), "--json", "--summary"])
    assert ins.exit_code == 0, ins.output
    ins_data = json.loads(ins.output)
    assert "tracks" in ins_data

    # validate (valid)
    val = runner.invoke(cli_app, ["validate", str(script), "--json"])
    assert val.exit_code == 0, val.output
    val_data = json.loads(val.output)
    assert val_data["ok"] is True

    # export-cues & import-cues
    edl_path = tmp_path / "cues.edl"
    ec = runner.invoke(cli_app, ["export-cues", str(script), str(edl_path), "--json"])
    assert ec.exit_code == 0, ec.output
    assert edl_path.exists()
    assert json.loads(ec.output)["cue_count"] == 3

    ic = runner.invoke(cli_app, ["import-cues", str(edl_path), "--json"])
    assert ic.exit_code == 0, ic.output
    assert json.loads(ic.output)["cue_count"] == 3

    # export-score to .mscz
    mscz_path = tmp_path / "score.mscz"
    es = runner.invoke(cli_app, ["export-score", str(script), str(mscz_path), "--json"])
    assert es.exit_code == 0, es.output
    assert mscz_path.exists()

    # convert wav -> opus & rf64
    wav_in = tmp_path / "in.wav"
    export_buffer(_sine_buffer(440.0, 0.3, 0.2), wav_in)
    opus_out = tmp_path / "out.opus"
    conv = runner.invoke(cli_app, ["convert", str(wav_in), str(opus_out), "--json"])
    assert conv.exit_code == 0, conv.output
    assert opus_out.exists()

    # restore
    restored = tmp_path / "restored.wav"
    res_cmd = runner.invoke(
        cli_app,
        [
            "restore",
            str(wav_in),
            str(restored),
            "--mode",
            "de_hum,denoise",
            "--mix",
            "0.5",
            "--json",
        ],
    )
    assert res_cmd.exit_code == 0, res_cmd.output
    assert restored.exists()
    assert json.loads(res_cmd.output)["stages"] == ["de_hum", "denoise"]

    # tag write & read
    flac_in = tmp_path / "tagme.flac"
    export_buffer(
        _sine_buffer(440.0, 0.3, 0.2),
        flac_in,
        config=ExportConfig(format=ExportFormat.FLAC),
    )
    tag_w = runner.invoke(
        cli_app,
        [
            "tag",
            str(flac_in),
            "--title",
            "Tagged",
            "--artist",
            "CLI",
            "--replaygain",
            "--json",
        ],
    )
    assert tag_w.exit_code == 0, tag_w.output
    tag_w_data = json.loads(tag_w.output)
    assert tag_w_data["mode"] == "write"
    assert tag_w_data["tags"]["title"] == "Tagged"
    assert "replaygain_track_gain" in tag_w_data["tags"]

    tag_r = runner.invoke(cli_app, ["tag", str(flac_in), "--json"])
    assert tag_r.exit_code == 0, tag_r.output
    assert json.loads(tag_r.output)["tags"]["artist"] == "CLI"
