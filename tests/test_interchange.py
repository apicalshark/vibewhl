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
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    CCEvent,
    FXChain,
    ModulationRoute,
    NoteEvent,
    Pattern,
    PatternClip,
    PitchBendEvent,
    SendRoute,
    Session,
    Synth,
)
from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.cli import app as cli_app
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.modulation import LFO
from vibewhl.core.timeline import NoteExpression
from vibewhl.theory import MeterChange, MeterMap


def _sine_buffer(freq_hz: float = 440.0, duration_sec: float = 0.5) -> AudioBuffer:
    n = round(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave * 0.8]))


def test_public_exports_present() -> None:
    import vibewhl.assembly.dawproject as dawproject_mod

    assert hasattr(dawproject_mod, "export_dawproject")
    assert hasattr(dawproject_mod, "import_dawproject")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.assembly"):
        assert hasattr(vibewhl, "export_dawproject")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.assembly"):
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
        fader_db=-1.5,
        pan=-0.2,
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -3.0), (4.0, 0.0)], curve="linear"
        ),
    )
    session.add_aux(
        "hall_aux",
        fader_db=-4.0,
        pan=0.1,
    )

    # Track 1: MIDI PatternClip with notes, CC, and pitch bend routed to drums_bus + pre-fader send to hall_aux
    pat = Pattern(
        name="Lead Riff",
        notes=[
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110, channel=0
            ),
            NoteEvent(
                pitch=64, start_beat=1.0, duration_beats=0.5, velocity=95, channel=0
            ),
            NoteEvent(
                pitch=67, start_beat=2.0, duration_beats=1.5, velocity=120, channel=1
            ),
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
        fader_db=-2.5,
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
        fader_db=-3.0,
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
    assert exp_report.is_lossless is True
    assert exp_report.approximated == []

    # Inspect ZIP contents
    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        assert "metadata.xml" in names
        assert "project.xml" in names
        audio_files = [
            n for n in names if n.startswith("audio/") and n.endswith(".wav")
        ]
        assert len(audio_files) == 1

    # Import back
    imported, imp_report = Session.from_dawproject(archive)
    assert isinstance(imp_report, InterchangeReport)
    assert imp_report.direction == "import"
    assert imp_report.dropped == []
    assert imp_report.is_lossless is False
    assert any(
        i.category == "instrument" and i.item.startswith("lead:")
        for i in imp_report.approximated
    )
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
    assert [
        (mc.bar, mc.numerator, mc.denominator) for mc in imported.meter_map.changes
    ] == [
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
    assert [
        (p.beat, p.value) for p in imported.buses["drums_bus"].volume_automation.points
    ] == [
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
    assert [
        (n.pitch, n.start_beat, n.duration_beats, n.velocity, n.channel)
        for n in pclip.pattern.notes
    ] == [
        (60, 0.0, 1.0, 110, 0),
        (64, 1.0, 0.5, 95, 0),
        (67, 2.0, 1.5, 120, 1),
    ]
    assert len(pclip.pattern.cc_events) == 3
    cc_set = {
        (c.controller, c.value, round(c.beat, 4), c.channel)
        for c in pclip.pattern.cc_events
    }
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
        .reverb(room_size=0.6, mix=0.3)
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
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -6.0), (4.0, 0.0)], curve="smooth"
        ),
        modulations=[
            ModulationRoute(target="lead_synth.pan", source=LFO(note="2n"), depth=0.5)
        ],
    )
    session.add_track("kick", _sine_buffer(60.0, 0.2))
    session.add_sidechain(
        target="lead_synth", trigger="kick", threshold_db=-24.0, ratio=6.0
    )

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
        zf.writestr(
            "project.xml",
            '<Project version="1.0"><Application name="x" version="1"/></Project>',
        )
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

    exp_res = runner.invoke(
        cli_app, ["export-dawproject", str(script), str(out_archive)]
    )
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


def test_cli_export_and_import_dawproject_json_success_and_errors(
    tmp_path: Path,
) -> None:
    """Both DAWproject CLI commands honor global/local --json and emit semantic CLIError envelopes."""
    script = tmp_path / "my_session.py"
    script.write_text(
        """from vibewhl import NoteEvent, Pattern, PatternClip, Session

def build_session() -> Session:
    s = Session(bpm=120.0, bars=4.0, title="JSON Demo")
    pat = Pattern(notes=[NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100)])
    s.add_track("synth", clips=[PatternClip(pattern=pat, start_beat=0.0)])
    return s
""",
        encoding="utf-8",
    )

    out_archive = tmp_path / "json_demo.dawproject"
    inspect_json = tmp_path / "inspect.json"
    runner = CliRunner()

    # Successful export with local --json
    exp_res = runner.invoke(
        cli_app, ["export-dawproject", str(script), str(out_archive), "--json"]
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert exp_res.stderr == ""
    exp_payload = json.loads(exp_res.stdout)
    assert exp_payload["source"] == str(script)
    assert exp_payload["output"] == str(out_archive)
    exp_report = exp_payload["report"]
    assert exp_report["format"] == "dawproject"
    assert exp_report["direction"] == "export"
    assert isinstance(exp_report["converted"], list)
    assert isinstance(exp_report["approximated"], list)
    assert isinstance(exp_report["dropped"], list)
    assert isinstance(exp_report["info"], list)
    assert exp_report["is_lossless"] is True

    # Successful import with local --json and -o inspection output
    imp_res = runner.invoke(
        cli_app,
        ["import-dawproject", str(out_archive), "-o", str(inspect_json), "--json"],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert imp_res.stderr == ""
    imp_payload = json.loads(imp_res.stdout)
    assert imp_payload["archive"] == str(out_archive)
    assert imp_payload["output"] == str(inspect_json)
    assert imp_payload["title"] == "JSON Demo"
    assert imp_payload["track_count"] == 1
    imp_report = imp_payload["report"]
    assert imp_report["format"] == "dawproject"
    assert imp_report["direction"] == "import"
    assert isinstance(imp_report["converted"], list)
    assert isinstance(imp_report["approximated"], list)
    assert isinstance(imp_report["dropped"], list)
    assert isinstance(imp_report["info"], list)
    assert isinstance(imp_report["is_lossless"], bool)
    assert inspect_json.exists()

    # Missing source file: both local --json and global --json -> exit 3 + FILE_NOT_FOUND
    missing_py = tmp_path / "missing.py"
    for argv in (
        [
            "export-dawproject",
            "--json",
            str(missing_py),
            str(tmp_path / "out.dawproject"),
        ],
        [
            "--json",
            "export-dawproject",
            str(missing_py),
            str(tmp_path / "out.dawproject"),
        ],
    ):
        res_missing = runner.invoke(cli_app, argv)
        assert res_missing.exit_code == 3
        assert res_missing.stderr == ""
        err_payload = json.loads(res_missing.stdout)
        assert err_payload["error_code"] == "FILE_NOT_FOUND"
        assert err_payload["category"] == "file_not_found"

    # Missing archive: both local --json and global --json -> exit 3 + FILE_NOT_FOUND
    missing_dp = tmp_path / "missing.dawproject"
    for argv in (
        ["import-dawproject", "--json", str(missing_dp)],
        ["--json", "import-dawproject", str(missing_dp)],
    ):
        res_missing = runner.invoke(cli_app, argv)
        assert res_missing.exit_code == 3
        assert res_missing.stderr == ""
        err_payload = json.loads(res_missing.stdout)
        assert err_payload["error_code"] == "FILE_NOT_FOUND"
        assert err_payload["category"] == "file_not_found"

    # Corrupt archive -> exit 2 + INVALID_ARGUMENT JSON
    bad_dp = tmp_path / "corrupt.dawproject"
    bad_dp.write_text("not a zip archive", encoding="utf-8")
    res_bad = runner.invoke(cli_app, ["import-dawproject", str(bad_dp), "--json"])
    assert res_bad.exit_code == 2
    assert res_bad.stderr == ""
    bad_payload = json.loads(res_bad.stdout)
    assert bad_payload["error_code"] == "INVALID_ARGUMENT"
    assert bad_payload["category"] == "invalid_argument"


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


@pytest.mark.parametrize(
    ("xml_encoding", "py_encoding"),
    [
        ("UTF-8", "utf-8"),
        ("UTF-8", "utf-8-sig"),
        ("UTF-16BE", "utf-16-be"),
        ("UTF-16LE", "utf-16-le"),
        ("UTF-16", "utf-16"),
    ],
)
@pytest.mark.parametrize("target", ["project.xml", "metadata.xml"])
def test_dawproject_rejects_xml_dtd_and_entity_across_encodings(
    tmp_path: Path,
    xml_encoding: str,
    py_encoding: str,
    target: str,
) -> None:
    """Parser-level Expat callbacks block DTD/ENTITY regardless of encoding or BOM."""
    archive = tmp_path / f"dtd_{target}_{py_encoding}.dawproject"
    valid_project = (
        f'<?xml version="1.0" encoding="{xml_encoding}"?>\n'
        '<Project version="1.0"><Transport/></Project>\n'
    ).encode(py_encoding)

    if target == "project.xml":
        project_bytes = (
            f'<?xml version="1.0" encoding="{xml_encoding}"?>\n'
            '<!DOCTYPE Project [<!ENTITY inert_marker "INERT_ENTITY_EXPANDED">]>\n'
            '<Project version="1.0"><Transport/></Project>\n'
        ).encode(py_encoding)
        metadata_bytes = None
    else:
        project_bytes = valid_project
        metadata_bytes = (
            f'<?xml version="1.0" encoding="{xml_encoding}"?>\n'
            '<!DOCTYPE MetaData [<!ENTITY inert_marker "INERT_ENTITY_EXPANDED">]>\n'
            "<MetaData><Title>&inert_marker;</Title></MetaData>\n"
        ).encode(py_encoding)

    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_bytes)
        if metadata_bytes is not None:
            zf.writestr("metadata.xml", metadata_bytes)

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        import_dawproject(archive)


def test_dawproject_allows_builtin_xml_entities_and_utf16be_valid_xml(
    tmp_path: Path,
) -> None:
    """Built-in XML character references and valid UTF-16-BE XML continue to import cleanly."""
    archive = tmp_path / "valid_utf16be.dawproject"
    project_bytes = (
        '<?xml version="1.0" encoding="UTF-16BE"?>\n'
        '<Project version="1.0"><Transport/></Project>\n'
    ).encode("utf-16-be")
    metadata_bytes = (
        '<?xml version="1.0" encoding="UTF-16BE"?>\n'
        "<MetaData><Title>Rock &amp; Roll &lt;v1&gt;&#10;</Title></MetaData>\n"
    ).encode("utf-16-be")
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_bytes)
        zf.writestr("metadata.xml", metadata_bytes)

    session, _report = import_dawproject(archive)
    assert session.title == "Rock & Roll <v1>"


def test_dawproject_malformed_metadata_falls_back_to_default_title(
    tmp_path: Path,
) -> None:
    """Malformed metadata.xml still raises ET.ParseError internally and falls back safely."""
    archive = tmp_path / "malformed_meta.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        zf.writestr("metadata.xml", "<MetaData><Title>unclosed</MetaData>")

    session, report = import_dawproject(archive)
    assert session.title == "vibewhl session"
    assert any(
        entry.item == "metadata.xml" and "Failed to parse metadata.xml" in entry.detail
        for entry in report.info
    )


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


def test_dawproject_rejects_zip_bomb_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vibewhl.assembly.dawproject as dp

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
        zf.writestr(
            "project.xml", '<Project version="1.0">' + (" " * 4096) + "</Project>"
        )
    monkeypatch.setattr(dp, "_MAX_XML_BYTES", 512)
    with pytest.raises(
        ValueError,
        match="exceeds maximum allowed size|exceeded uncompressed size limit",
    ):
        import_dawproject(archive_big_xml)


def test_dawproject_rejects_oversized_decoded_audio_flac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small compressed FLAC exceeding per-clip or cumulative decoded PCM caps fails fast."""
    import vibewhl.assembly.dawproject as dp

    # Create a tiny compressed 10-second silent FLAC (~a few KB on disk, 480,000 samples decoded)
    flac_path = tmp_path / "silent_10s.flac"
    sf.write(
        str(flac_path),
        np.zeros((SAMPLE_RATE * 10, 2), dtype=np.float32),
        SAMPLE_RATE,
        format="FLAC",
    )
    assert flac_path.stat().st_size < 16384  # Highly compressed

    xml_one = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="Test" version="1.0"/>
  <Transport>
    <Tempo id="t1" unit="bpm" value="120"/>
    <TimeSignature id="ts1" numerator="4" denominator="4"/>
  </Transport>
  <Structure>
    <Track id="trk1" name="AudioTrack" contentType="audio">
      <Channel id="ch1" name="AudioTrack" role="regular" audioChannels="2"/>
    </Track>
  </Structure>
  <Arrangement id="arr1">
    <Lanes id="l0" timeUnit="beats">
      <Lanes id="l1" track="trk1" timeUnit="beats">
        <Clips id="c1" timeUnit="beats">
          <Clip name="SilentFLAC" time="0" duration="4">
            <Audio id="a1" duration="10" channels="2" sampleRate="48000">
              <File path="audio/silent_10s.flac" external="false"/>
            </Audio>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>
"""
    archive_one = tmp_path / "flac_bomb.dawproject"
    with zipfile.ZipFile(archive_one, "w") as zf:
        zf.writestr("project.xml", xml_one)
        zf.write(flac_path, arcname="audio/silent_10s.flac")

    # Exceed per-clip decoded sample limit
    monkeypatch.setattr(dp, "_MAX_AUDIO_CLIP_SAMPLES", SAMPLE_RATE * 5)
    with pytest.raises(ValueError, match="decoded sample count exceeds"):
        import_dawproject(archive_one)
    monkeypatch.undo()

    # Exceed cumulative decoded sample limit across multiple distinct clips
    xml_two = xml_one.replace(
        "</Clips>",
        """          <Clip name="SilentFLAC2" time="4" duration="4">
            <Audio id="a2" duration="10" channels="2" sampleRate="48000">
              <File path="audio/silent_10s_b.flac" external="false"/>
            </Audio>
          </Clip>
        </Clips>""",
    )
    archive_two = tmp_path / "flac_cumulative.dawproject"
    with zipfile.ZipFile(archive_two, "w") as zf:
        zf.writestr("project.xml", xml_two)
        zf.write(flac_path, arcname="audio/silent_10s.flac")
        zf.write(flac_path, arcname="audio/silent_10s_b.flac")

    monkeypatch.setattr(dp, "_MAX_AUDIO_CLIP_SAMPLES", SAMPLE_RATE * 12)
    monkeypatch.setattr(dp, "_MAX_AUDIO_TOTAL_SAMPLES", SAMPLE_RATE * 15)
    with pytest.raises(
        ValueError,
        match="decoded sample count exceeds|cumulative decoded audio exceeds",
    ):
        import_dawproject(archive_two)


def test_audio_buffer_load_wav_max_samples_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AudioBuffer.load_wav enforces max_samples, channel counts, and chunked OGG/resampling bounds."""
    from types import SimpleNamespace

    # 1-second 44.1 kHz mono WAV -> ~48,000 samples at 48 kHz
    wav_44k = tmp_path / "one_sec_44k.wav"
    sf.write(
        str(wav_44k), np.zeros((44100, 1), dtype=np.float32), 44100, subtype="PCM_16"
    )
    buf = AudioBuffer.load_wav(wav_44k, max_samples=SAMPLE_RATE)
    assert buf.num_samples == SAMPLE_RATE
    with pytest.raises(ValueError, match="decoded sample count exceeds"):
        AudioBuffer.load_wav(wav_44k, max_samples=SAMPLE_RATE // 2)

    # Multi-channel (>2) file rejected before full decode
    wav_4ch = tmp_path / "four_ch.wav"
    sf.write(
        str(wav_4ch),
        np.zeros((1024, 4), dtype=np.float32),
        SAMPLE_RATE,
        subtype="PCM_16",
    )
    with pytest.raises(ValueError, match="unsupported channel count"):
        AudioBuffer.load_wav(wav_4ch, max_samples=SAMPLE_RATE)

    # Streaming OGG Vorbis file bounded even when sf.info().frames reports 0 (unknown length)
    ogg_path = tmp_path / "stream.ogg"
    sf.write(
        str(ogg_path),
        np.zeros((SAMPLE_RATE * 2, 2), dtype=np.float32),
        SAMPLE_RATE,
        format="OGG",
    )
    monkeypatch.setattr(
        sf,
        "info",
        lambda _p: SimpleNamespace(samplerate=SAMPLE_RATE, channels=2, frames=0),
    )
    with pytest.raises(ValueError, match="decoded sample count exceeds"):
        AudioBuffer.load_wav(ogg_path, max_samples=SAMPLE_RATE)


@pytest.mark.parametrize(
    "case_name,project_xml",
    [
        (
            "oversized_clip_time",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Structure><Track id="t1" name="T1"><Channel id="c1" role="regular"/></Track></Structure>
  <Arrangement>
    <Lanes timeUnit="beats">
      <Lanes track="t1" timeUnit="beats">
        <Clips timeUnit="beats">
          <Clip name="Huge" time="100000000" duration="1">
            <Notes><Note time="0" duration="1" key="60" vel="0.8"/></Notes>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>""",
        ),
        (
            "oversized_automation_point",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Structure>
    <Track id="t1" name="T1">
      <Channel id="c1" role="regular"><Volume id="v1" unit="decibel" value="0"/></Channel>
    </Track>
  </Structure>
  <Arrangement>
    <Lanes timeUnit="beats">
      <Points timeUnit="beats">
        <Target parameter="v1"/>
        <RealPoint time="100000000" value="0"/>
      </Points>
    </Lanes>
  </Arrangement>
</Project>""",
        ),
        (
            "oversized_tempo_automation",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Arrangement>
    <TempoAutomation>
      <RealPoint time="100000000" value="120"/>
    </TempoAutomation>
  </Arrangement>
</Project>""",
        ),
        (
            "oversized_meter_automation",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Arrangement>
    <TimeSignatureAutomation>
      <TimeSignaturePoint time="100000000" numerator="4" denominator="4"/>
    </TimeSignatureAutomation>
  </Arrangement>
</Project>""",
        ),
        (
            "oversized_marker",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Arrangement>
    <Markers timeUnit="beats">
      <Marker time="100000000" name="FarAway"/>
    </Markers>
  </Arrangement>
</Project>""",
        ),
        (
            "low_bpm_bypass",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="1.0"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Arrangement/>
</Project>""",
        ),
        (
            "slow_bpm_moderate_beats_exceeds_sample_cap",
            """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="10.0"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Structure><Track id="t1" name="T1"><Channel id="c1" role="regular"/></Track></Structure>
  <Arrangement>
    <Lanes timeUnit="beats">
      <Lanes track="t1" timeUnit="beats">
        <Clips timeUnit="beats">
          <Clip name="LongSlow" time="2000" duration="4">
            <Notes><Note time="0" duration="1" key="60" vel="0.8"/></Notes>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>""",
        ),
    ],
)
def test_dawproject_rejects_oversized_timeline_and_bpm(
    tmp_path: Path, case_name: str, project_xml: str
) -> None:
    """Crafted XML with huge timestamps or abusive BPM fails fast with ValueError."""
    archive = tmp_path / f"{case_name}.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_xml)
    with pytest.raises(ValueError):
        import_dawproject(archive)


def test_dawproject_rejects_oversized_warp_markers(tmp_path: Path) -> None:
    """Crafted <Warp> marker with huge destination time fails fast on import."""
    wav_path = tmp_path / "short.wav"
    sf.write(
        str(wav_path),
        np.zeros((4800, 2), dtype=np.float32),
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    project_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120"/><TimeSignature numerator="4" denominator="4"/></Transport>
  <Structure>
    <Track id="t1" name="WarpTrack" contentType="audio">
      <Channel id="c1" name="WarpTrack" role="regular" audioChannels="2"/>
    </Track>
  </Structure>
  <Arrangement>
    <Lanes timeUnit="beats">
      <Lanes track="t1" timeUnit="beats">
        <Clips timeUnit="beats">
          <Clip name="WarpClip" time="0" duration="2">
            <Warps contentTimeUnit="seconds">
              <Audio duration="0.1" channels="2" sampleRate="48000">
                <File path="audio/short.wav" external="false"/>
              </Audio>
              <Warp contentTime="0.0" time="0.0"/>
              <Warp contentTime="0.1" time="10000000"/>
            </Warps>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
</Project>
"""
    archive = tmp_path / "warp_dos.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_xml)
        zf.write(wav_path, arcname="audio/short.wav")

    with pytest.raises(
        ValueError, match="Warp marker.*exceeds maximum allowed warp duration"
    ):
        import_dawproject(archive)


# ---------------------------------------------------------------------------
# Versioned vibewhl sidecar, limit reporting, and bar-length accuracy tests
# ---------------------------------------------------------------------------


def test_sidecar_roundtrip_preserves_arrangement_and_gain_staging(
    tmp_path: Path,
) -> None:
    """Sidecar round-trip preserves chord_lane, key_map, Section.mute, tail length, bars, and trim_db vs fader_db."""
    session = Session(bpm=120.0, bars=4.0, title="Sidecar Roundtrip")
    session.add_bus("music_bus", trim_db=-2.0, fader_db=-1.5)
    pat = Pattern(
        name="Pulse",
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        length_beats=1.0,
    )
    session.add_track(
        "keys",
        clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=1.0)],
        trim_db=-3.5,
        fader_db=-2.0,
        bus="music_bus",
    )
    session.playlist.sections.add_section(
        "Intro", start_beat=0.0, length_beats=8.0, mute=False
    )
    session.playlist.sections.add_section(
        "Drop", start_beat=8.0, length_beats=8.0, mute=True
    )
    session.playlist.chord_lane.add_chord(0.0, "Am9", 8.0)
    session.playlist.chord_lane.add_chord(8.0, "Fmaj7", 8.0)
    session.playlist.key_map.add(0.0, "A", "minor", label="Main")
    session.playlist.key_map.add(8.0, "C", "major", label="Relative")

    archive = tmp_path / "sidecar_roundtrip.dawproject"
    exp_report = session.export_dawproject(archive)

    # Export reports external-DAW v1.0 limitations as approximated when sidecar is enabled
    assert exp_report.is_lossless is False
    approx_items = {issue.item for issue in exp_report.approximated}
    assert "bus:music_bus.trim_db" in approx_items
    assert "keys.trim_db" in approx_items
    assert "section:Drop.mute" in approx_items
    assert "chord_lane:2" in approx_items
    assert "key_map:2" in approx_items
    assert exp_report.dropped == []
    assert "sidecar:vibewhl/extensions.json" in exp_report.converted

    # Archive contains versioned sidecar and keeps project.xml strictly v1.0
    with zipfile.ZipFile(archive, "r") as zf:
        assert "vibewhl/extensions.json" in zf.namelist()
        sidecar_data = json.loads(zf.read("vibewhl/extensions.json").decode("utf-8"))
        assert sidecar_data["schema_version"] == 4
        assert sidecar_data["session"]["bars"] == pytest.approx(4.0)
        proj_xml = zf.read("project.xml").decode("utf-8")
        assert "chord_lane" not in proj_xml
        assert "key_map" not in proj_xml
        assert "trim_db" not in proj_xml

    imported, imp_report = Session.from_dawproject(archive)
    assert imp_report.dropped == []
    assert all(i.category == "instrument" for i in imp_report.approximated)
    assert "sidecar:vibewhl/extensions.json" in imp_report.converted
    assert imported.bars == pytest.approx(4.0)

    # Gain staging split preserved on both track and bus
    assert imported.tracks["keys"].trim_db == pytest.approx(-3.5)
    assert imported.tracks["keys"].fader_db == pytest.approx(-2.0)
    assert imported.buses["music_bus"].trim_db == pytest.approx(-2.0)
    assert imported.buses["music_bus"].fader_db == pytest.approx(-1.5)

    # Sections preserved including tail length (8.0 beats) and mute flag
    secs = imported.playlist.sections.sections
    assert [(s.name, s.start_beat, s.length_beats, s.mute) for s in secs] == [
        ("Intro", 0.0, 8.0, False),
        ("Drop", 8.0, 8.0, True),
    ]

    # Chord lane preserved
    chords = imported.playlist.chord_lane.blocks
    assert [(b.start_beat, b.duration_beats, b.chord.symbol) for b in chords] == [
        (0.0, 8.0, "Am9"),
        (8.0, 8.0, "Fmaj7"),
    ]

    # Key map preserved
    keys = imported.playlist.key_map.markers
    assert [(m.start_beat, m.tonic, m.mode, m.label) for m in keys] == [
        (0.0, "A", "minor", "Main"),
        (8.0, "C", "major", "Relative"),
    ]


def test_house_starter_roundtrip_preserves_exact_bars_with_and_without_sidecar(
    tmp_path: Path,
) -> None:
    """Built-in House Starter template (124 BPM, 4.0 bars) round-trips to 4.0 bars with and without sidecar."""
    from vibewhl.cli import _load_session_from_script
    from vibewhl.cli_templates import scaffold_session

    script_path = scaffold_session(tmp_path / "house_starter", template="house")
    session = _load_session_from_script(script_path)
    assert session.bpm == pytest.approx(124.0)
    assert session.bars == pytest.approx(4.0)

    for include_sidecar in (True, False):
        archive = tmp_path / f"house_sidecar_{include_sidecar}.dawproject"
        export_dawproject(session, archive, include_vibewhl_sidecar=include_sidecar)
        with zipfile.ZipFile(archive, "r") as zf:
            has_sidecar = "vibewhl/extensions.json" in zf.namelist()
            assert has_sidecar is include_sidecar

        imported, _ = import_dawproject(archive)
        assert imported.bars == pytest.approx(4.0)


def test_export_without_sidecar_reports_limits_and_includes_section_end_beats(
    tmp_path: Path,
) -> None:
    """Export with include_vibewhl_sidecar=False logs dropped/approximated limits and imports section-aware bars."""
    session = Session(bpm=120.0, bars=4.0, title="No Sidecar Limits")
    session.add_bus("sub", trim_db=-1.0, fader_db=-2.0)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        length_beats=1.0,
    )
    session.add_track(
        "lead",
        clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=1.0)],
        trim_db=-4.0,
        fader_db=-1.0,
        bus="sub",
    )
    session.playlist.sections.add_section("Intro", start_beat=0.0, length_beats=8.0)
    session.playlist.sections.add_section(
        "Drop", start_beat=8.0, length_beats=8.0, mute=True
    )
    session.playlist.chord_lane.add_chord(0.0, "Am9", 4.0)
    session.playlist.key_map.add(0.0, "A", "minor")

    archive = tmp_path / "no_sidecar.dawproject"
    exp_report = session.export_dawproject(archive, include_vibewhl_sidecar=False)

    with zipfile.ZipFile(archive, "r") as zf:
        assert "vibewhl/extensions.json" not in zf.namelist()

    dropped_items = {issue.item for issue in exp_report.dropped}
    approx_items = {issue.item for issue in exp_report.approximated}
    assert "chord_lane:1" in dropped_items
    assert "key_map:1" in dropped_items
    assert "section:Drop.mute" in dropped_items
    assert "lead.trim_db" in approx_items
    assert "bus:sub.trim_db" in approx_items

    # Standard XML import without sidecar includes section end beats in max_beat
    # (Intro: 0..8, Drop: 8..12 -> max_beat=12.0 -> 3.0 bars, NOT 1.0 bar from the 1-beat clip)
    imported, _ = import_dawproject(archive)
    assert imported.bars == pytest.approx(3.0)
    assert imported.tracks["lead"].fader_db == pytest.approx(-5.0)
    assert imported.tracks["lead"].trim_db == pytest.approx(0.0)
    assert imported.buses["sub"].fader_db == pytest.approx(-3.0)
    assert imported.buses["sub"].trim_db == pytest.approx(0.0)


@pytest.mark.parametrize(
    "bad_sidecar_bytes",
    [
        b"{not valid json",
        json.dumps({"schema_version": 999, "session": {"bars": 4.0}}).encode("utf-8"),
        json.dumps({"schema_version": 1, "session": {"bars": -2.0}}).encode("utf-8"),
        json.dumps(
            {
                "schema_version": 1,
                "chord_lane": [
                    {
                        "start_beat": 0.0,
                        "duration_beats": 4.0,
                        "chord": "NOT_A_CHORD_$$$",
                    }
                ],
            }
        ).encode("utf-8"),
    ],
)
def test_import_malformed_or_unsupported_sidecar_falls_back_gracefully(
    tmp_path: Path, bad_sidecar_bytes: bytes
) -> None:
    """Corrupted or unknown-version vibewhl/extensions.json falls back to project.xml with an InterchangeReport notice."""
    session = Session(bpm=120.0, bars=2.0, title="Fallback Test")
    pat = Pattern(
        notes=[NoteEvent(pitch=64, start_beat=0.0, duration_beats=4.0, velocity=100)],
        length_beats=4.0,
    )
    session.add_track(
        "synth",
        clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=4.0)],
        fader_db=-3.0,
    )

    clean_archive = tmp_path / "clean.dawproject"
    export_dawproject(session, clean_archive, include_vibewhl_sidecar=False)

    corrupt_archive = tmp_path / "corrupt_sidecar.dawproject"
    with (
        zipfile.ZipFile(clean_archive, "r") as zin,
        zipfile.ZipFile(corrupt_archive, "w") as zout,
    ):
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("vibewhl/extensions.json", bad_sidecar_bytes)

    imported, imp_report = import_dawproject(corrupt_archive)
    assert imported.title == "Fallback Test"
    assert "synth" in imported.tracks
    assert imported.tracks["synth"].fader_db == pytest.approx(-3.0)
    assert any(
        issue.category == "sidecar" and "vibewhl/extensions.json" in issue.item
        for issue in imp_report.dropped
    )


def test_sidecar_security_limits_and_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce bounded JSON byte limits and symlink rejection on vibewhl/extensions.json."""
    import stat

    import vibewhl.assembly.dawproject as dp

    # Oversized sidecar rejected via _MAX_SIDECAR_BYTES
    big_sidecar_archive = tmp_path / "big_sidecar.dawproject"
    with zipfile.ZipFile(big_sidecar_archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        zf.writestr(
            "vibewhl/extensions.json",
            json.dumps({"schema_version": 1, "padding": "x" * 2048}),
        )
    monkeypatch.setattr(dp, "_MAX_SIDECAR_BYTES", 256)
    with pytest.raises(
        ValueError,
        match="exceeds maximum allowed size|exceeded uncompressed size limit",
    ):
        import_dawproject(big_sidecar_archive)
    monkeypatch.undo()

    # Symlinked sidecar rejected
    symlink_sidecar_archive = tmp_path / "symlink_sidecar.dawproject"
    with zipfile.ZipFile(symlink_sidecar_archive, "w") as zf:
        zf.writestr("project.xml", '<Project version="1.0"><Transport/></Project>')
        zi = zipfile.ZipInfo("vibewhl/extensions.json")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        import_dawproject(symlink_sidecar_archive)


def test_meter_map_bar_calculation_uses_epsilon_tolerance(tmp_path: Path) -> None:
    """Audio clip ending at 16.000004 beats under a MeterMap resolves to 4.0 bars without inflating to 5.0."""
    project_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="ExternalDAW" version="1.0"/>
  <Transport>
    <Tempo id="t1" unit="bpm" value="124"/>
    <TimeSignature id="ts1" numerator="4" denominator="4"/>
  </Transport>
  <Structure>
    <Track id="trk1" name="Synth" contentType="notes" loaded="true">
      <Channel id="ch1" name="Synth" role="regular" audioChannels="2">
        <Volume id="v1" unit="decibel" value="0"/>
      </Channel>
    </Track>
  </Structure>
  <Arrangement id="arr1">
    <Lanes id="l0" timeUnit="beats">
      <Lanes id="l1" track="trk1" timeUnit="beats">
        <Clips id="c1" timeUnit="beats">
          <Clip name="FourBarsPlusEps" time="0" duration="16.000004" contentTimeUnit="beats">
            <Notes id="n1">
              <Note time="0" duration="1" key="60" vel="0.8"/>
            </Notes>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
    <TimeSignatureAutomation id="tsa1" timeUnit="beats">
      <Target parameter="ts1"/>
      <TimeSignaturePoint time="0" numerator="4" denominator="4"/>
    </TimeSignatureAutomation>
  </Arrangement>
</Project>
"""
    archive = tmp_path / "meter_eps.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("project.xml", project_xml)

    imported, _ = import_dawproject(archive)
    assert imported.meter_map is not None
    assert imported.bars == pytest.approx(4.0)


def test_dawproject_lossless_audio_only_roundtrip(tmp_path: Path) -> None:
    """Audio-only session using post-FX fader_db (zero trim_db) round-trips losslessly."""
    session = Session(bpm=120.0, bars=2.0, title="Lossless Audio")
    session.add_bus("sub", fader_db=-2.0, pan=0.1, solo=False)
    session.add_track(
        "pad", _sine_buffer(330.0, 0.25), fader_db=-3.0, pan=-0.1, bus="sub"
    )

    archive = tmp_path / "lossless.dawproject"
    exp_report = export_dawproject(session, archive)
    assert exp_report.is_lossless, exp_report.summary()

    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless, imp_report.summary()
    assert imported.tracks["pad"].fader_db == pytest.approx(-3.0, abs=1e-4)
    assert imported.buses["sub"].fader_db == pytest.approx(-2.0, abs=1e-4)


def test_dawproject_master_gain_db_and_bus_solo_roundtrip(tmp_path: Path) -> None:
    """Session.master_gain_db and Bus.solo round-trip faithfully via standard DAWproject XML."""
    session = Session(
        bpm=122.0, bars=2.0, title="Master & Bus Solo", master_gain_db=-3.5
    )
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


def test_dawproject_reports_dropped_and_approximated_mixer_and_midi_fx(
    tmp_path: Path,
) -> None:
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
    # With vibewhl sidecar enabled (default), trim_db and fader_db are restored separately
    assert imported.buses["mix_bus"].trim_db == pytest.approx(1.5, abs=1e-4)
    assert imported.buses["mix_bus"].fader_db == pytest.approx(-2.0, abs=1e-4)
    assert imported.tracks["keys"].trim_db == pytest.approx(-2.0, abs=1e-4)
    assert imported.tracks["keys"].fader_db == pytest.approx(-1.0, abs=1e-4)
    assert imp_report.is_lossless is False
    assert any(i.category == "instrument" for i in imp_report.approximated)

    # Without sidecar, trim_db is folded into fader_db for external DAW compatibility
    archive_plain = tmp_path / "diagnostics_plain.dawproject"
    export_dawproject(session, archive_plain, include_vibewhl_sidecar=False)
    imported_plain, _ = import_dawproject(archive_plain)
    assert imported_plain.buses["mix_bus"].fader_db == pytest.approx(-0.5, abs=1e-4)
    assert imported_plain.tracks["keys"].fader_db == pytest.approx(-3.0, abs=1e-4)


def test_dawproject_import_placeholder_instrument_validates_and_renders(
    tmp_path: Path,
) -> None:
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
    export_dawproject(session, archive, include_vibewhl_sidecar=False)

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


def test_dawproject_stores_wav_uncompressed_and_deflates_metadata(
    tmp_path: Path,
) -> None:
    """Embedded WAV entries use ZIP_STORED while XML and JSON sidecar remain ZIP_DEFLATED."""
    session = Session(bpm=120.0, bars=1.0, title="Compression Check")
    session.add_track("audio_bed", _sine_buffer(220.0, 0.25))

    archive = tmp_path / "compression_check.dawproject"
    export_dawproject(session, archive, include_vibewhl_sidecar=True)

    with zipfile.ZipFile(archive, "r") as zf:
        infos = {info.filename: info for info in zf.infolist()}
        assert infos["metadata.xml"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["project.xml"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["vibewhl/extensions.json"].compress_type == zipfile.ZIP_DEFLATED
        wav_entries = [
            info
            for name, info in infos.items()
            if name.startswith("audio/") and name.endswith(".wav")
        ]
        assert wav_entries, "Expected at least one embedded audio/*.wav entry"
        for info in wav_entries:
            assert info.compress_type == zipfile.ZIP_STORED


def test_dawproject_v3_sidecar_roundtrips_take_lanes_instruments_multiout_and_post_master_fx(
    tmp_path: Path,
) -> None:
    """Sidecar v3 preserves TakeLane takes, DrumKit buffers + pad_configs multi-out, and non-rack post_master_fx."""
    from vibewhl.core.comping import CompRegion, TakeLane
    from vibewhl.fx.chain import FXChain
    from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer

    session = Session(bpm=120.0, bars=2.0, title="V3 Sidecar Full")
    session.add_bus("kick_bus")
    take_a = AudioClip(source=_sine_buffer(220.0, 0.5), start_beat=0.0, gain_db=-1.0)
    take_b = AudioClip(source=_sine_buffer(440.0, 0.5), start_beat=0.0, gain_db=-2.0)
    session.add_track("vox", _sine_buffer(220.0, 0.25))
    session.playlist.take_lanes["vox"] = TakeLane(
        name="vox_takes",
        takes=[take_a, take_b],
        comp_regions=[
            CompRegion(start_beat=0.0, end_beat=1.0, take_index=0),
            CompRegion(start_beat=1.0, end_beat=2.0, take_index=1),
        ],
    )
    kick_buf = _sine_buffer(60.0, 0.2)
    kit = DrumKit(
        pads={
            36: DrumPad(
                layers=[DrumPadLayer(buffer=kick_buf)],
                gain_db=-1.5,
                pan=0.1,
                output_bus="kick_bus",
            )
        }
    )
    pat = Pattern(
        name="Beat",
        notes=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110)],
        length_beats=2.0,
    )
    session.add_instrument_track("drums", kit, pattern=pat)
    session.post_master_fx = FXChain().gain(-1.5)

    archive = tmp_path / "v3_full.dawproject"
    export_dawproject(session, archive)

    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        assert "vibewhl/extensions.json" in names
        assert any(n.startswith("vibewhl/media/") and n.endswith(".wav") for n in names)

    imported, _ = Session.from_dawproject(archive)
    assert "vox" in imported.playlist.take_lanes
    restored_lane = imported.playlist.take_lanes["vox"]
    assert len(restored_lane.takes) == 2
    assert len(restored_lane.comp_regions) == 2
    drums_trk = imported.tracks["drums"]
    assert not hasattr(drums_trk, "_drum_kit_multi_out_sidecar")
    assert isinstance(drums_trk.instrument, DrumKit)
    assert drums_trk.instrument.pad_configs[36].output_bus == "kick_bus"
    assert drums_trk.instrument.pad_configs[36].gain_db == pytest.approx(-1.5)
    assert imported.post_master_fx is not None
    assert len(imported.post_master_fx) == 1
    val = imported.validate()
    assert val.ok is True, val.summary()
    out_bundle = imported.render(tmp_path / "v3_render")
    assert out_bundle.mix_path.exists()
    assert float(np.max(np.abs(out_bundle.mix.data))) > 0.01


def test_dawproject_legacy_v2_take_lane_without_takes_is_quarantined_with_warning(
    tmp_path: Path,
) -> None:
    """Legacy v2 sidecar TakeLane with comp_regions but no takes is quarantined instead of corrupting session."""
    session = Session(bpm=120.0, bars=1.0, title="Legacy V2")
    session.add_track("vox", _sine_buffer(220.0, 0.25))
    archive = tmp_path / "legacy_v2.dawproject"
    export_dawproject(session, archive)

    v2_archive = tmp_path / "legacy_v2_mutated.dawproject"
    with (
        zipfile.ZipFile(archive, "r") as zin,
        zipfile.ZipFile(v2_archive, "w") as zout,
    ):
        for item in zin.infolist():
            if item.filename == "vibewhl/extensions.json":
                data = json.loads(zin.read(item.filename).decode("utf-8"))
                data["schema_version"] = 2
                data["take_lanes"] = {
                    "vox": {
                        "name": "vox",
                        "mute": False,
                        "default_crossfade_ms": 10.0,
                        "comp_regions": [
                            {"start_beat": 0.0, "end_beat": 2.0, "take_index": 0}
                        ],
                    }
                }
                zout.writestr(item.filename, json.dumps(data))
            else:
                zout.writestr(item, zin.read(item.filename))

    imported, report = Session.from_dawproject(v2_archive)
    assert "vox" not in imported.playlist.take_lanes
    assert any(
        issue.category == "take_lane" and issue.item == "vox"
        for issue in report.dropped
    )
    assert imported.validate().ok is True


def test_dawproject_zero_temp_wav_staging_and_bit_exact_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export and import of audio clips + sidecar take lanes use zero TemporaryDirectory WAV staging."""
    import tempfile as tempfile_mod

    sr = SAMPLE_RATE
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    tone_arr = np.vstack(
        [0.35 * np.sin(2.0 * np.pi * 440.0 * t), 0.25 * np.cos(2.0 * np.pi * 330.0 * t)]
    )
    clip_buf = AudioBuffer(tone_arr)

    from vibewhl.core.comping import TakeLane

    session = Session(bpm=120.0, bars=2.0, title="Zero Temp Staging")
    session.add_track(
        "vox",
        clips=[AudioClip(source=clip_buf, start_beat=0.0, length_beats=1.0)],
    )
    session.playlist.take_lanes["vox"] = TakeLane(
        name="vox",
        takes=[AudioClip(source=clip_buf, start_beat=0.0, length_beats=1.0)],
    )

    def _forbid_tempdir(*args, **kwargs):
        raise AssertionError("TemporaryDirectory must not be used for WAV staging")

    monkeypatch.setattr(tempfile_mod, "TemporaryDirectory", _forbid_tempdir)

    archive = tmp_path / "in_memory.dawproject"
    session.export_dawproject(archive, include_vibewhl_sidecar=True)

    with zipfile.ZipFile(archive, "r") as zf:
        wav_infos = [info for info in zf.infolist() if info.filename.endswith(".wav")]
        assert wav_infos, "Expected embedded WAV assets in .dawproject archive"
        for info in wav_infos:
            assert info.compress_type == zipfile.ZIP_STORED

    imported, _ = Session.from_dawproject(archive)
    imp_clips = imported.playlist.clips_for("vox")
    assert len(imp_clips) == 1
    assert isinstance(imp_clips[0], AudioClip)
    assert imp_clips[0].source.num_samples == clip_buf.num_samples
    assert np.allclose(imp_clips[0].source.data, clip_buf.data, atol=1e-5)
    assert "vox" in imported.playlist.take_lanes
    assert len(imported.playlist.take_lanes["vox"].takes) == 1


def test_audio_buffer_from_array_single_copy_and_caller_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AudioBuffer.from_array avoids double copy when non-aliasing and never freezes caller arrays."""
    import io as io_mod

    # 1. Aliasing C-contiguous (2, N) float32 caller array must NOT be frozen or shared
    caller_c = np.ascontiguousarray(np.ones((2, 128), dtype=np.float32) * 0.25)
    buf_c = AudioBuffer.from_array(caller_c)
    assert caller_c.flags.writeable is True
    assert not np.shares_memory(buf_c.data, caller_c)
    caller_c[0, 0] = -1.0
    assert float(buf_c.data[0, 0]) == pytest.approx(0.25)

    # 2. Non-aliasing (N, 2) channel-last array uses _from_trusted (single copy)
    trusted_calls: list[int] = []
    orig_trusted = AudioBuffer._from_trusted

    @classmethod  # type: ignore[misc]
    def _spy_trusted(cls, arr: np.ndarray) -> AudioBuffer:
        trusted_calls.append(arr.shape[1])
        return orig_trusted.__func__(cls, arr)

    monkeypatch.setattr(AudioBuffer, "_from_trusted", _spy_trusted)
    frames_ch = np.ascontiguousarray(np.ones((256, 2), dtype=np.float32) * 0.5)
    buf_fc = AudioBuffer.from_frames_channels(frames_ch)
    assert trusted_calls == [256]
    assert buf_fc.data.flags.writeable is False
    assert frames_ch.flags.writeable is True

    # 3. Single-open load_wav (does not call sf.info) and bounded load_wav_bytes
    def _forbid_sf_info(*args, **kwargs):
        raise AssertionError("sf.info should not be called by load_wav")

    monkeypatch.setattr(sf, "info", _forbid_sf_info)
    wav_path = tmp_path / "bounded.wav"
    buf_fc.save_wav(wav_path, subtype="PCM_24")
    loaded = AudioBuffer.load_wav(wav_path, max_samples=512)
    assert loaded.num_samples == 256
    assert np.allclose(loaded.data, buf_fc.data, atol=1e-5)

    with pytest.raises(ValueError, match="exceeds maximum allowed limit"):
        AudioBuffer.load_wav(wav_path, max_samples=100)

    wav_io = io_mod.BytesIO()
    buf_fc.save_wav_file(wav_io, subtype="FLOAT")
    raw = wav_io.getvalue()
    loaded_mem = AudioBuffer.load_wav_bytes(raw, max_samples=512, name="mem.wav")
    assert np.array_equal(loaded_mem.data, buf_fc.data)
    with pytest.raises(ValueError, match="exceeds maximum allowed limit"):
        AudioBuffer.load_wav_bytes(raw, max_samples=100, name="mem.wav")
