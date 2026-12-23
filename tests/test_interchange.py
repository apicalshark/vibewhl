"""Tests for pure-Python bidirectional .dawproject v1.0 import and export (Phase 6)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

import vibewhl
from vibewhl import (
    LFO,
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    CCEvent,
    FXChain,
    InterchangeReport,
    MeterChange,
    MeterMap,
    ModulationRoute,
    NoteEvent,
    NoteExpression,
    Pattern,
    PatternClip,
    PitchBendEvent,
    SendRoute,
    Session,
    Synth,
    export_dawproject,
    import_dawproject,
)
from vibewhl.cli import app as cli_app


def _sine_buffer(freq_hz: float = 440.0, duration_sec: float = 0.5) -> AudioBuffer:
    n = round(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave * 0.8]))


def test_public_exports_present() -> None:
    assert hasattr(vibewhl, "export_dawproject")
    assert hasattr(vibewhl, "import_dawproject")
    assert hasattr(Session, "export_dawproject")
    assert hasattr(Session, "from_dawproject")


def test_full_multitrack_roundtrip(tmp_path: Path) -> None:
    """Round-trip tracks, buses, auxes, pre/post sends, tempo ramps, 7/8 meter, audio, MIDI+CC+bend, automation."""
    meter_map = MeterMap(
        changes=(
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=7, denominator=8),
            MeterChange(bar=4, numerator=5, denominator=4),
        )
    )
    session = Session(
        bpm=124.0,
        bars=6.0,
        beats_per_bar=4,
        title="Hybrid Roundtrip Test",
        tempo_points=[(0.0, 124.0), (8.0, 140.0)],
        meter_map=meter_map,
    )

    # Submix bus and Aux bus
    session.add_bus(
        "drums_bus",
        gain_db=-1.5,
        pan=-0.2,
        volume_automation=AutomationLane.from_pairs([(0.0, -3.0), (4.0, 0.0)], curve="linear"),
    )
    session.add_aux(
        "hall_aux",
        gain_db=-4.0,
        pan=0.1,
    )

    # Track 1: MIDI PatternClip with notes, CC, and pitch bend routed to drums_bus + pre-fader send to hall_aux
    pat = Pattern(
        name="Lead Riff",
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110, channel=0),
            NoteEvent(pitch=64, start_beat=1.0, duration_beats=0.5, velocity=95, channel=0),
            NoteEvent(pitch=67, start_beat=2.0, duration_beats=1.5, velocity=120, channel=1),
        ],
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.0, channel=0),
            CCEvent(controller=64, value=0, beat=3.5, channel=0),
            CCEvent(controller=11, value=80, beat=1.0, channel=0),
        ],
        pitch_bends=[
            PitchBendEvent(semitones=1.5, beat=2.0, channel=1),
            PitchBendEvent(semitones=0.0, beat=3.0, channel=1),
        ],
        length_beats=4.0,
    )
    session.add_track(
        "lead",
        clips=[PatternClip(pattern=pat, start_beat=2.0, length_beats=4.0)],
        gain_db=-2.5,
        pan=0.35,
        bus="drums_bus",
        sends={"hall_aux": SendRoute(target="hall_aux", gain_db=-6.0, pre_fader=True)},
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -6.0), (4.0, 0.0), (8.0, -3.0)], curve="linear"
        ),
        pan_automation=AutomationLane.from_pairs(
            [(0.0, -0.5), (4.0, 0.5)], curve="step"
        ),
        solo=True,
    )

    # Track 2: AudioClip with trim & fades routed to master + post-fader send to hall_aux
    buf = _sine_buffer(440.0, duration_sec=0.5)
    aclip = AudioClip(
        source=buf,
        start_beat=1.5,
        trim_start_sec=0.05,
        trim_end_sec=0.45,
        fade_in_ms=10.0,
        fade_out_ms=20.0,
        length_beats=2.0,
    )
    session.add_track(
        "vox_audio",
        clips=[aclip],
        gain_db=-3.0,
        pan=-0.4,
        mute=True,
        sends={"hall_aux": SendRoute(target="hall_aux", gain_db=-9.0, pre_fader=False)},
    )

    session.playlist.sections.add_section("Intro", start_beat=0.0, length_beats=8.0)
    session.playlist.sections.add_section("Drop", start_beat=8.0, length_beats=7.0)

    archive = tmp_path / "roundtrip.dawproject"
    exp_report = session.export_dawproject(archive, metadata={"artist": "vibewhl-test"})
    assert isinstance(exp_report, InterchangeReport)
    assert exp_report.direction == "export"
    assert exp_report.dropped == []
    assert exp_report.is_lossless is False
    assert {i.item for i in exp_report.approximated} == {"lead.trim_db", "vox_audio.trim_db"}

    # Inspect ZIP contents
    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        assert "metadata.xml" in names
        assert "project.xml" in names
        audio_files = [n for n in names if n.startswith("audio/") and n.endswith(".wav")]
        assert len(audio_files) == 1

    # Import back
    imported, imp_report = Session.from_dawproject(archive)
    assert isinstance(imp_report, InterchangeReport)
    assert imp_report.direction == "import"
    assert imp_report.dropped == []
    assert imp_report.is_lossless is False
    assert any(i.category == "instrument" and i.item.startswith("lead:") for i in imp_report.approximated)
    assert isinstance(imported.tracks["lead"].instrument, Synth)
    assert imported.tracks["vox_audio"].instrument is None
    assert imported.validate().ok is True

    # Verify Session metadata & transport
    assert imported.title == "Hybrid Roundtrip Test"
    assert imported.bpm == pytest.approx(124.0)
    assert len(imported.tempo_points) == 2
    assert imported.tempo_points[0] == pytest.approx((0.0, 124.0))
    assert imported.tempo_points[1] == pytest.approx((8.0, 140.0))

    # Verify MeterMap (4/4 -> 7/8 -> 5/4)
    assert imported.meter_map is not None
    assert [(mc.bar, mc.numerator, mc.denominator) for mc in imported.meter_map.changes] == [
        (0, 4, 4),
        (2, 7, 8),
        (4, 5, 4),
    ]

    # Verify Buses & Auxes
    assert set(imported.buses.keys()) == {"drums_bus", "hall_aux"}
    assert imported.buses["drums_bus"].is_aux is False
    assert imported.buses["drums_bus"].fader_db == pytest.approx(-1.5, abs=1e-4)
    assert imported.buses["drums_bus"].pan == pytest.approx(-0.2, abs=1e-4)
    assert imported.buses["hall_aux"].is_aux is True
    assert imported.buses["hall_aux"].fader_db == pytest.approx(-4.0, abs=1e-4)
    assert imported.buses["drums_bus"].volume_automation is not None
    assert [(p.beat, p.value) for p in imported.buses["drums_bus"].volume_automation.points] == [
        pytest.approx((0.0, -3.0)),
        pytest.approx((4.0, 0.0)),
    ]

    # Verify Tracks, Routing, Sends
    assert set(imported.tracks.keys()) == {"lead", "vox_audio"}
    lead = imported.tracks["lead"]
    assert lead.bus == "drums_bus"
    assert lead.fader_db == pytest.approx(-2.5, abs=1e-4)
    assert lead.pan == pytest.approx(0.35, abs=1e-4)
    assert lead.solo is True
    assert lead.mute is False
    assert isinstance(lead.sends, dict)
    assert "hall_aux" in lead.sends
    lead_send = lead.sends["hall_aux"]
    assert isinstance(lead_send, SendRoute)
    assert lead_send.pre_fader is True
    assert lead_send.gain_db == pytest.approx(-6.0, abs=1e-4)

    vox = imported.tracks["vox_audio"]
    assert vox.bus == "master"
    assert vox.mute is True
    assert vox.pan == pytest.approx(-0.4, abs=1e-4)
    assert isinstance(vox.sends, dict)
    vox_send = vox.sends["hall_aux"]
    assert isinstance(vox_send, SendRoute)
    assert vox_send.pre_fader is False
    assert vox_send.gain_db == pytest.approx(-9.0, abs=1e-4)

    # Verify MIDI PatternClip (notes, CCs, pitch bends)
    assert len(lead.clips) == 1
    pclip = lead.clips[0]
    assert isinstance(pclip, PatternClip)
    assert pclip.start_beat == pytest.approx(2.0)
    assert pclip.length_beats == pytest.approx(4.0)
    assert len(pclip.pattern.notes) == 3
    assert [(n.pitch, n.start_beat, n.duration_beats, n.velocity, n.channel) for n in pclip.pattern.notes] == [
        (60, 0.0, 1.0, 110, 0),
        (64, 1.0, 0.5, 95, 0),
        (67, 2.0, 1.5, 120, 1),
    ]
    assert len(pclip.pattern.cc_events) == 3
    cc_set = {(c.controller, c.value, round(c.beat, 4), c.channel) for c in pclip.pattern.cc_events}
    assert (64, 127, 0.0, 0) in cc_set
    assert (64, 0, 3.5, 0) in cc_set
    assert (11, 80, 1.0, 0) in cc_set
    assert len(pclip.pattern.pitch_bends) == 2
    assert pclip.pattern.pitch_bends[0].semitones == pytest.approx(1.5, abs=1e-4)
    assert pclip.pattern.pitch_bends[0].channel == 1

    # Verify Track Automation (linear volume & step pan)
    assert lead.volume_automation is not None
    assert lead.volume_automation.curve == "linear"
    assert [(p.beat, p.value) for p in lead.volume_automation.points] == [
        pytest.approx((0.0, -6.0)),
        pytest.approx((4.0, 0.0)),
        pytest.approx((8.0, -3.0)),
    ]
    assert lead.pan_automation is not None
    assert lead.pan_automation.curve == "step"
    assert [(p.beat, p.value) for p in lead.pan_automation.points] == [
        pytest.approx((0.0, -0.5), abs=1e-4),
        pytest.approx((4.0, 0.5), abs=1e-4),
    ]

    # Verify AudioClip
    assert len(vox.clips) == 1
    imp_aclip = vox.clips[0]
    assert isinstance(imp_aclip, AudioClip)
    assert imp_aclip.start_beat == pytest.approx(1.5)
    assert imp_aclip.trim_start_sec == pytest.approx(0.05, abs=1e-4)
    assert imp_aclip.trim_end_sec == pytest.approx(0.45, abs=1e-4)
    assert imp_aclip.fade_in_ms == pytest.approx(10.0, abs=1e-2)
    assert imp_aclip.fade_out_ms == pytest.approx(20.0, abs=1e-2)
    assert isinstance(imp_aclip.source, AudioBuffer)
    assert imp_aclip.source.sample_rate == SAMPLE_RATE
    assert imp_aclip.source.shape == buf.shape

    # Verify Markers / Sections
    assert [s.name for s in imported.playlist.sections.sections] == ["Intro", "Drop"]


def test_stepwise_tempo_roundtrip(tmp_path: Path) -> None:
    """Stepwise tempo jumps round-trip via hold interpolation with exact beat-to-second timing."""
    session = Session(
        bpm=100.0,
        bars=4.0,
        tempo_points=[(0.0, 100.0), (4.0, 100.0), (4.0, 150.0)],
    )
    session.add_track("click", _sine_buffer(1000.0, 0.1))

    archive = tmp_path / "tempo_step.dawproject"
    export_dawproject(session, archive)
    imported, _ = import_dawproject(archive)

    assert imported.timeline.beats_to_seconds(4.0) == pytest.approx(
        session.timeline.beats_to_seconds(4.0), abs=1e-4
    )
    assert imported.timeline.beats_to_seconds(8.0) == pytest.approx(
        session.timeline.beats_to_seconds(8.0), abs=1e-4
    )


def test_lossy_features_reported_truthfully(tmp_path: Path) -> None:
    """Custom Faust synths, FXChain stages, smoothstep automation, sidechains, modulations, and note slides appear in InterchangeReport."""
    session = Session(bpm=128.0, bars=4.0, title="Lossy Diagnostics Test")
    synth = Synth("supersaw")

    fx = (
        FXChain()
        .highpass(100.0)
        .peak_eq(1200.0, gain_db=3.0, q=1.5)
        .compressor(threshold_db=-16.0, ratio=4.0, attack_ms=5.0, release_ms=80.0)
        .reverb(room_size=0.6, wet_level=0.3)
        .distortion(drive_db=10.0)
    )
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            velocity=100,
            slide=True,
            expression=NoteExpression(pitch=[(0.0, 0.0), (0.5, 100.0)]),
        )
    ]
    session.add_instrument_track(
        "lead_synth",
        synth,
        pattern=notes,
        fx=fx,
        volume_automation=AutomationLane.from_pairs([(0.0, -6.0), (4.0, 0.0)], curve="smooth"),
        modulations=[ModulationRoute(target="lead_synth.pan", source=LFO(note="2n"), depth=0.5)],
    )
    session.add_track("kick", _sine_buffer(60.0, 0.2))
    session.add_sidechain(target="lead_synth", trigger="kick", threshold_db=-24.0, ratio=6.0)

    archive = tmp_path / "lossy.dawproject"
    exp_report = export_dawproject(session, archive)

    assert exp_report.is_lossless is False
    dropped_cats = {issue.category for issue in exp_report.dropped}
    approx_cats = {issue.category for issue in exp_report.approximated}

    assert "instrument" in dropped_cats
    assert "effects" in dropped_cats  # distortion
    assert "sidechain" in dropped_cats
    assert "modulation" in dropped_cats
    assert "notes" in dropped_cats  # slide + expression

    assert "effects" in approx_cats  # EQ, compressor, reverb
    assert "automation" in approx_cats  # smoothstep -> linear

    # Import back and verify EQ/Compressor/Reverb reconstructed as approximated FXChain
    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless is False
    assert any(i.category == "effects" for i in imp_report.approximated)
    imp_fx = imported.tracks["lead_synth"].fx
    assert imp_fx is not None
    assert len(imp_fx.stages) == 4  # highpass, peak_eq, compressor, reverb


def test_import_resamples_non_48khz_mono_audio(tmp_path: Path) -> None:
    """Embedded non-48 kHz mono WAV assets are resampled via AudioBuffer.load_wav to 48 kHz stereo float32."""
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    mono = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_file = tmp_path / "mono_44k.wav"
    sf.write(str(wav_file), mono, sr, subtype="PCM_16")

    project_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="ExternalDAW" version="1.0"/>
  <Transport>
    <Tempo id="t1" unit="bpm" value="120"/>
    <TimeSignature id="ts1" numerator="4" denominator="4"/>
  </Transport>
  <Structure>
    <Track id="trk1" name="Guitar" contentType="audio" loaded="true">
      <Channel id="ch1" name="Guitar" role="regular" audioChannels="2">
        <Devices>
          <Vst3Plugin id="vst1" deviceName="ThirdPartyAmp" deviceRole="audioFX"/>
        </Devices>
        <Volume id="v1" unit="decibel" value="-2.0"/>
      </Channel>
    </Track>
  </Structure>
  <Arrangement id="arr1">
    <Lanes id="l0" timeUnit="beats">
      <Lanes id="l1" track="trk1" timeUnit="beats">
        <Clips id="c1" timeUnit="beats">
          <Clip name="Riff" time="0" duration="1" contentTimeUnit="seconds" playStart="0" playStop="0.5">
            <Audio id="a1" duration="0.5" channels="1" sampleRate="44100">
              <File path="audio/mono_44k.wav" external="false"/>
            </Audio>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>
"""
    archive = tmp_path / "external_44k.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_xml)
        zf.write(wav_file, arcname="audio/mono_44k.wav")

    imported, report = import_dawproject(archive)
    assert report.is_lossless is False
    assert any("ThirdPartyAmp" in i.item for i in report.dropped)

    aclip = imported.tracks["Guitar"].clips[0]
    assert isinstance(aclip, AudioClip)
    assert isinstance(aclip.source, AudioBuffer)
    assert aclip.source.sample_rate == SAMPLE_RATE
    assert aclip.source.shape[0] == 2
    assert aclip.source.data.dtype == np.float32
    assert abs(aclip.source.num_samples - int(SAMPLE_RATE * 0.5)) <= 4


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../evil.txt",
        "audio/../../evil.wav",
        "/etc/passwd",
        "C:\\Windows\\system.ini",
    ],
)
def test_import_rejects_malicious_zip_paths(tmp_path: Path, bad_entry: str) -> None:
    """ZIP entry paths with directory traversal or absolute paths are rejected before reading."""
    archive = tmp_path / "malicious.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Application name="x" version="1"/></Project>')
        zf.writestr(bad_entry, b"pwned")

    with pytest.raises(ValueError, match="rejected"):
        import_dawproject(archive)


def test_import_rejects_malformed_archives(tmp_path: Path) -> None:
    # Not a ZIP
    not_zip = tmp_path / "bad.dawproject"
    not_zip.write_text("not a zip file", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid .dawproject ZIP"):
        import_dawproject(not_zip)

    # Missing project.xml
    no_proj = tmp_path / "no_project.dawproject"
    with zipfile.ZipFile(no_proj, "w") as zf:
        zf.writestr("metadata.xml", "<MetaData><Title>Empty</Title></MetaData>")
    with pytest.raises(ValueError, match="missing 'project.xml'"):
        import_dawproject(no_proj)

    # Corrupt XML
    bad_xml = tmp_path / "bad_xml.dawproject"
    with zipfile.ZipFile(bad_xml, "w") as zf:
        zf.writestr("project.xml", "<Project><unclosed>")
    with pytest.raises(ValueError, match="Malformed XML"):
        import_dawproject(bad_xml)

    # External file reference is safely ignored/dropped (never read from disk)
    ext_ref = tmp_path / "external_ref.dawproject"
    ext_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="x" version="1"/>
  <Structure>
    <Track id="t1" name="ExtTrack" contentType="audio">
      <Channel id="c1" name="ExtTrack" role="regular" audioChannels="2"/>
    </Track>
  </Structure>
  <Arrangement id="a1">
    <Lanes id="l0" timeUnit="beats">
      <Lanes id="l1" track="t1" timeUnit="beats">
        <Clips id="cl1" timeUnit="beats">
          <Clip name="ExtClip" time="0" duration="2">
            <Audio id="au1" duration="1" channels="2" sampleRate="48000">
              <File path="/etc/passwd" external="true"/>
            </Audio>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>
"""
    with zipfile.ZipFile(ext_ref, "w") as zf:
        zf.writestr("project.xml", ext_xml)
    sess, rep = import_dawproject(ext_ref)
    assert rep.is_lossless is False
    assert any(i.category == "audio" for i in rep.dropped)
    assert sess.tracks["ExtTrack"].clips == []


def test_cli_export_and_import_dawproject(tmp_path: Path) -> None:
    """CLI commands `export-dawproject` and `import-dawproject` execute cleanly and print InterchangeReport.summary()."""
    script = tmp_path / "my_session.py"
    script.write_text(
        """from vibewhl import NoteEvent, Pattern, PatternClip, Session

def build_session() -> Session:
    s = Session(bpm=118.0, bars=4.0, title="CLI Demo")
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)])
    s.add_track("piano", clips=[PatternClip(pattern=pat, start_beat=0.0)])
    return s
""",
        encoding="utf-8",
    )

    out_archive = tmp_path / "cli_demo.dawproject"
    inspect_json = tmp_path / "inspect.json"
    runner = CliRunner()

    exp_res = runner.invoke(cli_app, ["export-dawproject", str(script), str(out_archive)])
    assert exp_res.exit_code == 0, exp_res.output
    assert out_archive.exists()
    assert "[DAWPROJECT export]" in exp_res.output

    imp_res = runner.invoke(
        cli_app, ["import-dawproject", str(out_archive), "--output", str(inspect_json)]
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert "[DAWPROJECT import]" in imp_res.output
    assert "CLI Demo" in imp_res.output
    data = json.loads(inspect_json.read_text(encoding="utf-8"))
    assert data["title"] == "CLI Demo"
    assert data["bpm"] == pytest.approx(118.0)
    assert "piano" in data["tracks"]


# ---------------------------------------------------------------------------
# Security regression tests (ZIP-bomb, symlink, duplicate path, XML DTD/ENTITY)
# ---------------------------------------------------------------------------

def test_dawproject_rejects_xml_doctype_and_entity(tmp_path: Path) -> None:
    archive = tmp_path / "xxe.dawproject"
    malicious_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<!DOCTYPE Project [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<Project version="1.0"><Transport/></Project>'
    )
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", malicious_xml)
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        import_dawproject(archive)


def test_dawproject_rejects_zip_symlink(tmp_path: Path) -> None:
    import stat

    archive = tmp_path / "symlink.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        zi = zipfile.ZipInfo("audio/link.wav")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        import_dawproject(archive)


def test_dawproject_rejects_duplicate_normalized_paths(tmp_path: Path) -> None:
    archive = tmp_path / "dup.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        zf.writestr("./project.xml", '<Project version="1.0"><Transport/></Project>')
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        import_dawproject(archive)


def test_dawproject_rejects_zip_bomb_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vibewhl.core.dawproject as dp

    # Exceed member count limit
    archive_many = tmp_path / "many.dawproject"
    with zipfile.ZipFile(archive_many, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        for i in range(5):
            zf.writestr(f"audio/f{i}.txt", "x")
    monkeypatch.setattr(dp, "_MAX_ZIP_MEMBERS", 3)
    with pytest.raises(ValueError, match="too many entries"):
        import_dawproject(archive_many)
    monkeypatch.undo()

    # Exceed per-entry XML size limit
    archive_big_xml = tmp_path / "bigxml.dawproject"
    with zipfile.ZipFile(archive_big_xml, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0">' + (" " * 4096) + "</Project>")
    monkeypatch.setattr(dp, "_MAX_XML_BYTES", 512)
    with pytest.raises(ValueError, match="exceeds maximum allowed size|exceeded uncompressed size limit"):
        import_dawproject(archive_big_xml)


# ---------------------------------------------------------------------------
# Fidelity, diagnostics, and fallback placeholder synth tests
# ---------------------------------------------------------------------------


def test_dawproject_lossless_audio_only_roundtrip(tmp_path: Path) -> None:
    """Audio-only session using post-FX fader_db (zero trim_db) round-trips losslessly."""
    session = Session(bpm=120.0, bars=2.0, title="Lossless Audio")
    session.add_bus("sub", fader_db=-2.0, pan=0.1, solo=False)
    session.add_track("pad", _sine_buffer(330.0, 0.25), fader_db=-3.0, pan=-0.1, bus="sub")

    archive = tmp_path / "lossless.dawproject"
    exp_report = export_dawproject(session, archive)
    assert exp_report.is_lossless, exp_report.summary()

    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless, imp_report.summary()
    assert imported.tracks["pad"].fader_db == pytest.approx(-3.0, abs=1e-4)
    assert imported.buses["sub"].fader_db == pytest.approx(-2.0, abs=1e-4)


def test_dawproject_master_gain_db_and_bus_solo_roundtrip(tmp_path: Path) -> None:
    """Session.master_gain_db and Bus.solo round-trip faithfully via standard DAWproject XML."""
    session = Session(bpm=122.0, bars=2.0, title="Master & Bus Solo", master_gain_db=-3.5)
    session.add_bus("drums", fader_db=-1.0, solo=True)
    session.add_aux("reverb_aux", fader_db=-6.0, solo=False)
    session.add_track("kick", _sine_buffer(80.0, 0.2), fader_db=-2.0, bus="drums")

    archive = tmp_path / "master_bus_solo.dawproject"
    exp_report = export_dawproject(session, archive)
    assert exp_report.is_lossless, exp_report.summary()

    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless, imp_report.summary()
    assert imported.master_gain_db == pytest.approx(-3.5, abs=1e-4)
    assert imported.buses["drums"].solo is True
    assert imported.buses["reverb_aux"].solo is False

    # Also verify standalone <Channel> master and bus nodes (external DAW format)
    standalone_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="ExternalDAW" version="1.0"/>
  <Structure>
    <Channel id="ch_m" name="Master" role="master" audioChannels="2">
      <Volume id="vm" unit="decibel" value="-2.25"/>
    </Channel>
    <Channel id="ch_b" name="SubBus" role="submix" audioChannels="2" destination="ch_m" solo="true">
      <Volume id="vb" unit="decibel" value="-1.5"/>
    </Channel>
  </Structure>
</Project>
"""
    ext_archive = tmp_path / "standalone_channels.dawproject"
    with zipfile.ZipFile(ext_archive, "w") as zf:
        zf.writestr("project.xml", standalone_xml)
    ext_sess, _ = import_dawproject(ext_archive)
    assert ext_sess.master_gain_db == pytest.approx(-2.25, abs=1e-4)
    assert ext_sess.buses["SubBus"].solo is True


def test_dawproject_reports_dropped_and_approximated_mixer_and_midi_fx(tmp_path: Path) -> None:
    """Non-default master_width, bus.phase_invert, track/clip midi_fx, and trim_db are reported."""
    from vibewhl.core.midi_fx import MidiFXChain

    session = Session(
        bpm=126.0,
        bars=2.0,
        title="Full Diagnostics",
        master_gain_db=-1.5,
        master_width=1.35,
    )
    session.add_bus(
        "mix_bus",
        trim_db=1.5,
        fader_db=-2.0,
        phase_invert=True,
        solo=True,
    )
    pat = Pattern(
        name="Chords",
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        length_beats=4.0,
    )
    pclip = PatternClip(
        pattern=pat,
        start_beat=0.0,
        length_beats=4.0,
        midi_fx=MidiFXChain().velocity(scale=0.9),
    )
    session.add_track(
        "keys",
        clips=[pclip],
        trim_db=-2.0,
        fader_db=-1.0,
        bus="mix_bus",
        midi_fx=MidiFXChain().humanize(timing_beats=0.01),
    )

    archive = tmp_path / "diagnostics.dawproject"
    exp_report = export_dawproject(session, archive)
    assert exp_report.is_lossless is False

    dropped_items = {i.item for i in exp_report.dropped}
    approx_items = {i.item for i in exp_report.approximated}

    assert "master.master_width" in dropped_items
    assert "bus:mix_bus.phase_invert" in dropped_items
    assert "keys.midi_fx" in dropped_items
    assert "keys:PatternClip@0.0.midi_fx" in dropped_items

    assert "bus:mix_bus.trim_db" in approx_items
    assert "keys.trim_db" in approx_items

    imported, imp_report = import_dawproject(archive)
    assert imported.master_gain_db == pytest.approx(-1.5, abs=1e-4)
    assert imported.buses["mix_bus"].solo is True
    assert imported.buses["mix_bus"].fader_db == pytest.approx(-0.5, abs=1e-4)
    assert imported.tracks["keys"].fader_db == pytest.approx(-3.0, abs=1e-4)
    assert imp_report.is_lossless is False
    assert any(i.category == "instrument" for i in imp_report.approximated)


def test_dawproject_import_placeholder_instrument_validates_and_renders(tmp_path: Path) -> None:
    """Imported tracks with live PatternClip notes get a fallback Synth, pass validate(), and render()."""
    session = Session(bpm=120.0, bars=1.0, title="Renderable Roundtrip")
    pat = Pattern(
        name="Melody",
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=100),
        ],
        length_beats=2.0,
    )
    session.add_instrument_track("synth_lead", Synth("supersaw"), pattern=pat)
    session.add_track(
        "muted_notes",
        clips=[PatternClip(pattern=pat, start_beat=0.0, mute=True)],
    )
    session.add_track("audio_bed", _sine_buffer(220.0, 0.25))

    archive = tmp_path / "renderable.dawproject"
    export_dawproject(session, archive)

    # Default placeholder instrument
    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless is False
    assert any(
        i.category == "instrument" and i.item.startswith("synth_lead:Synth(")
        for i in imp_report.approximated
    )
    assert isinstance(imported.tracks["synth_lead"].instrument, Synth)
    assert imported.tracks["muted_notes"].instrument is None
    assert imported.tracks["audio_bed"].instrument is None

    val = imported.validate()
    assert val.ok is True, val.summary()
    assert not any(issue.code == "missing_pattern_instrument" for issue in val.issues)

    bundle = imported.render(tmp_path / "render_out")
    assert bundle.mix_path.exists()
    assert float(np.max(np.abs(bundle.mix.data))) > 0.01

    # Custom placeholder_instrument factory via Session.from_dawproject
    imported_custom, custom_report = Session.from_dawproject(
        archive,
        placeholder_instrument=lambda: Synth("pluck"),
    )
    assert isinstance(imported_custom.tracks["synth_lead"].instrument, Synth)
    assert imported_custom.tracks["synth_lead"].instrument.preset == "pluck"
    assert any(
        i.category == "instrument" and "Synth(pluck)" in i.item
        for i in custom_report.approximated
    )
