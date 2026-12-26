"""Tests for pure-Python bidirectional REAPER .rpp project interchange."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import SendRoute, Session, export_rpp, import_rpp
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.instruments import Synth
from vibewhl.theory.meter import MeterChange, MeterMap


def test_rpp_roundtrip_buses_sends_media_midi_and_automation(tmp_path: Path) -> None:
    meter_map = MeterMap(
        changes=(
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=3, denominator=4),
        )
    )
    session = Session(
        bpm=128.0,
        beats_per_bar=4,
        tempo_points=[(0.0, 128.0), (8.0, 140.0)],
        meter_map=meter_map,
    )
    session.playlist.sections.add_section("Intro", 0.0, 8.0)
    session.playlist.sections.add_section("Drop", 8.0, 8.0)

    # Folder submix bus + Aux return bus
    session.add_bus("DrumsBus", fader_db=-2.0, pan=0.1)
    hall = session.add_bus("HallVerb", fader_db=-3.0)
    hall.is_aux = True

    # Audio clip track routed into DrumsBus + sending to HallVerb
    t = np.linspace(0.0, 0.25, SAMPLE_RATE // 4, endpoint=False, dtype=np.float32)
    tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([tone, tone]))

    vol_lane = AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=-6.0, curve="linear"),
            AutomationPoint(beat=4.0, value=0.0, curve="step"),
        ]
    )
    pan_lane = AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=-0.5, curve="linear"),
            AutomationPoint(beat=4.0, value=0.5, curve="linear"),
        ]
    )

    session.add_track(
        "Kick",
        bus="DrumsBus",
        fader_db=-1.5,
        pan=-0.2,
        mute=False,
        solo=True,
        sends={"HallVerb": SendRoute(target="HallVerb", gain_db=-6.0, tap="pre_fader")},
        volume_automation=vol_lane,
        pan_automation=pan_lane,
        clips=[AudioClip(source=buf, start_beat=0.0, length_beats=2.0)],
    )

    # MIDI clip track
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=92),
        ],
        length_beats=4.0,
        cc_events=[CCEvent(beat=0.5, controller=74, value=80)],
        pitch_bends=[PitchBendEvent(beat=1.0, semitones=0.5)],
    )
    session.add_track(
        "Lead",
        instrument=Synth("epiano"),
        clips=[PatternClip(pattern=pat, start_beat=2.0, length_beats=4.0)],
    )

    rpp_path = tmp_path / "project.rpp"
    export_report = session.export_rpp(rpp_path)
    assert export_report.format == "rpp"
    assert export_report.direction == "export"
    assert rpp_path.exists()
    text = rpp_path.read_text(encoding="utf-8")
    assert "<REAPER_PROJECT" in text
    assert "ISBUS 1 1" in text
    assert "AUXRECV" in text
    assert "<SOURCE WAVE" in text
    assert "<SOURCE MIDI" in text
    assert "<VOLENV2" in text
    assert "<PANENV2" in text

    imported, import_report = Session.from_rpp(rpp_path)
    assert import_report.format == "rpp"
    assert import_report.direction == "import"
    assert imported.timeline.bpm == pytest.approx(128.0)
    assert len(imported.timeline.tempo_points) >= 2
    assert [s.name for s in imported.playlist.sections.sections] == ["Intro", "Drop"]

    assert "DrumsBus" in imported.buses
    assert "HallVerb" in imported.buses
    assert imported.buses["HallVerb"].is_aux is True

    kick = imported.tracks["Kick"]
    assert kick.bus == "DrumsBus"
    assert kick.fader_db == pytest.approx(-1.5, abs=0.05)
    assert kick.pan == pytest.approx(-0.2, abs=0.01)
    assert kick.solo is True
    assert "HallVerb" in kick.sends
    send_route = kick.sends["HallVerb"]
    assert isinstance(send_route, SendRoute)
    assert send_route.tap == "pre_fader"
    assert send_route.gain_db == pytest.approx(-6.0, abs=0.05)
    assert kick.volume_automation is not None
    assert len(kick.volume_automation.points) == 2
    assert kick.pan_automation is not None
    assert len(kick.pan_automation.points) == 2
    assert len(kick.clips) == 1
    assert isinstance(kick.clips[0], AudioClip)
    assert isinstance(kick.clips[0].source, AudioBuffer)
    assert kick.clips[0].source.num_samples == buf.num_samples

    lead = imported.tracks["Lead"]
    assert lead.instrument is not None
    assert len(lead.clips) == 1
    assert isinstance(lead.clips[0], PatternClip)
    assert [n.pitch for n in lead.clips[0].pattern.notes] == [60, 64]
    assert len(lead.clips[0].pattern.cc_events) == 1
    assert len(lead.clips[0].pattern.pitch_bends) == 1


def test_rpp_unsupported_fxchain_and_unknown_chunks_reported(tmp_path: Path) -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <MYSTERY_CHUNK
    FOO 1
  >
  <TRACK
    NAME "SynthTrack"
    VOLPAN 1 0 -1 -1 1
    MUTESOLO 0 0 0
    ISBUS 0 0
    <FXCHAIN
      SHOW 0
      <VST "VST3: DemoPlugin" demo.vst3 0 "" 1234
      >
    >
    <ITEM
      POSITION 0
      LENGTH 2
      SOFFS 0
      NAME "MidiItem"
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 3c 64
        E 960 80 3c 00
      >
    >
  >
>
"""
    rpp_path = tmp_path / "fx.rpp"
    rpp_path.write_text(rpp_text, encoding="utf-8")
    session, report = import_rpp(rpp_path)
    assert "SynthTrack" in session.tracks
    assert session.tracks["SynthTrack"].instrument is not None
    dropped_items = {issue.item for issue in report.dropped}
    assert "fxchain:SynthTrack" in dropped_items
    assert "chunk:<MYSTERY_CHUNK>" in dropped_items
    approx_items = {issue.item for issue in report.approximated}
    assert "instrument:SynthTrack" in approx_items


def test_rpp_security_limits_and_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl.assembly import rpp as rpp_mod

    # 1. Missing file
    with pytest.raises(AssetNotFoundError):
        import_rpp(tmp_path / "missing.rpp")

    # 2. Path traversal in <SOURCE WAVE>
    trav_rpp = tmp_path / "trav.rpp"
    trav_rpp.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Audio"
    <ITEM
      POSITION 0
      LENGTH 1
      <SOURCE WAVE
        FILE "../escape.wav"
      >
    >
  >
>
""",
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="traversal"):
        import_rpp(trav_rpp)

    # 3. Absolute path in <SOURCE WAVE>
    abs_rpp = tmp_path / "abs.rpp"
    abs_rpp.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Audio"
    <ITEM
      POSITION 0
      LENGTH 1
      <SOURCE WAVE
        FILE "/etc/passwd"
      >
    >
  >
>
""",
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="Absolute"):
        import_rpp(abs_rpp)

    # 4. Symlink media file rejected
    outside = tmp_path / "outside.wav"
    AudioBuffer.silence(4800).save_wav(outside)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    link_wav = proj_dir / "link.wav"
    link_wav.symlink_to(outside)
    sym_rpp = proj_dir / "sym.rpp"
    sym_rpp.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Audio"
    <ITEM
      POSITION 0
      LENGTH 1
      <SOURCE WAVE
        FILE "link.wav"
      >
    >
  >
>
""",
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="Symlink"):
        import_rpp(sym_rpp)

    # 5. Excessive nesting depth rejected
    deep_rpp = tmp_path / "deep.rpp"
    monkeypatch.setattr(rpp_mod, "_MAX_RPP_DEPTH", 4)
    deep_rpp.write_text(
        "<REAPER_PROJECT\n<A\n<B\n<C\n<D\n>\n>\n>\n>\n>\n",
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="maximum depth"):
        import_rpp(deep_rpp)

    # 6. Max file size rejected
    monkeypatch.setattr(rpp_mod, "_MAX_RPP_BYTES", 32)
    big_rpp = tmp_path / "big.rpp"
    big_rpp.write_text(
        "<REAPER_PROJECT 0.1 '7.0' 0\n" + " " * 64 + "\n>\n", encoding="utf-8"
    )
    with pytest.raises(ParameterValidationError, match="exceeds maximum"):
        import_rpp(big_rpp)

    # 7. Export type validation
    with pytest.raises(TypeValidationError):
        export_rpp("not_a_session", tmp_path / "bad.rpp")  # type: ignore[arg-type]


def test_rpp_16_bar_roundtrip_multi_meter_auxrecv_and_lossless_audit(
    tmp_path: Path,
) -> None:
    """Item 7: 16-bar round-trip, cumulative multi-meter, AUXRECV collision avoidance, lossless audit, and CLI warnings."""
    import json

    from typer.testing import CliRunner

    from vibewhl.cli import app
    from vibewhl.core.playlist import MeterMap, PatternClip
    from vibewhl.fx import FXChain
    from vibewhl.instruments import Synth
    from vibewhl.theory.meter import MeterChange

    # 1. 16-bar session round-trip + audible render
    s16 = Session(bpm=120.0, bars=16.0, title="SixteenBars")
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100),
            NoteEvent(pitch=64, start_beat=60.0, duration_beats=4.0, velocity=100),
        ],
        length_beats=64.0,
    )
    s16.add_track(
        "Lead",
        instrument=Synth("epiano"),
        clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=64.0)],
    )
    rpp_16 = tmp_path / "sixteen.rpp"
    export_rpp(s16, rpp_16)
    imp_16, _ = import_rpp(rpp_16)
    assert imp_16.bars >= 16.0
    imp_16.tracks["Lead"].instrument = Synth("epiano")
    rendered = imp_16.render_preview()
    assert float(np.max(np.abs(rendered.mix.data))) > 0.01

    # 2. Cumulative multi-meter 4/4 bar 0, 3/4 bar 2, 5/4 bar 4
    mm = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=3, denominator=4),
            MeterChange(bar=4, numerator=5, denominator=4),
        ]
    )
    s_meter = Session(bpm=120.0, bars=6.0, meter_map=mm, title="MultiMeter")
    s_meter.add_track(
        "Keys",
        clips=[
            PatternClip(
                pattern=Pattern(
                    notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)],
                    length_beats=4.0,
                ),
                start_beat=0.0,
                length_beats=4.0,
            )
        ],
    )
    rpp_meter = tmp_path / "meter.rpp"
    export_rpp(s_meter, rpp_meter)
    imp_meter, _ = import_rpp(rpp_meter)
    changes = [(c.bar, c.numerator, c.denominator) for c in imp_meter.meter_map.changes]
    assert changes == [(0, 4, 4), (2, 3, 4), (4, 5, 4)]

    # 3. AUXRECV targeting a track that also has items avoids Track/Bus collision
    aux_rpp = tmp_path / "aux_collision.rpp"
    aux_rpp.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Guitar"
    <ITEM
      POSITION 0
      LENGTH 2
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 3c 64
        E 960 80 3c 00
      >
    >
  >
  <TRACK
    NAME "DelayTrack"
    AUXRECV 0 0 0.5 0 0 0 0 0 0 -1:U 0
    <ITEM
      POSITION 0
      LENGTH 2
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 40 64
        E 960 80 40 00
      >
    >
  >
>
""",
        encoding="utf-8",
    )
    imp_aux, aux_rep = import_rpp(aux_rpp)
    assert "DelayTrack" in imp_aux.tracks
    assert "DelayTrack (Aux)" in imp_aux.buses
    assert any(
        i.category == "routing" and "DelayTrack" in i.item for i in aux_rep.approximated
    )

    # 4. Unsupported non-default mix state returns is_lossless=False
    s_fx = Session(bpm=120.0, bars=2.0, title="WithFX")
    s_fx.add_track(
        "Pad",
        clips=[
            PatternClip(
                pattern=Pattern(
                    notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)],
                    length_beats=4.0,
                ),
                start_beat=0.0,
                length_beats=4.0,
            )
        ],
        fx=FXChain().reverb(room_size=0.5),
    )
    rep_fx = export_rpp(s_fx, tmp_path / "with_fx.rpp")
    assert rep_fx.is_lossless is False
    assert rep_fx.dropped or rep_fx.approximated

    # 5. CLI init --from project.rpp --json surfaces non-empty warnings
    runner = CliRunner()
    proj_dir = tmp_path / "proj_from_aux"
    res = runner.invoke(app, ["init", str(proj_dir), "--from", str(aux_rpp), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["warnings"], f"Expected non-empty warnings, got {payload}"


def test_rpp_import_bounds_audio_decode_before_full_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized clips and cumulative multi-clip budgets fail fast before full decode."""
    import soundfile as sf

    from vibewhl.assembly import rpp as rpp_mod
    from vibewhl.core.buffer import SAMPLE_RATE

    # 1. Single oversized FLAC clip rejected before SoundFile.read decodes frames
    clip_limit = SAMPLE_RATE // 4  # 0.25s limit for fast test
    monkeypatch.setattr(rpp_mod, "_MAX_AUDIO_CLIP_SAMPLES", clip_limit)
    monkeypatch.setattr(rpp_mod, "_MAX_AUDIO_TOTAL_SAMPLES", clip_limit * 2)

    flac_path = tmp_path / "oversized.flac"
    sf.write(
        str(flac_path),
        np.zeros((clip_limit + 1024, 2), dtype=np.float32),
        SAMPLE_RATE,
        format="FLAC",
    )
    rpp_oversized = tmp_path / "oversized.rpp"
    rpp_oversized.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Audio"
    <ITEM
      POSITION 0
      LENGTH 1
      <SOURCE WAVE
        FILE "oversized.flac"
      >
    >
  >
>
""",
        encoding="utf-8",
    )

    read_frames = 0
    orig_read = sf.SoundFile.read

    def spy_read(self: sf.SoundFile, *args: object, **kwargs: object) -> np.ndarray:
        nonlocal read_frames
        data = orig_read(self, *args, **kwargs)
        read_frames += int(data.shape[0])
        return data

    monkeypatch.setattr(sf.SoundFile, "read", spy_read)
    with pytest.raises(ParameterValidationError, match="exceeds maximum"):
        import_rpp(rpp_oversized)
    assert read_frames == 0

    # 2. Cumulative multi-clip budget rejects clip exceeding remaining_samples and zero-budget clip
    half_path = tmp_path / "half.flac"
    sf.write(
        str(half_path),
        np.zeros((clip_limit, 2), dtype=np.float32),
        SAMPLE_RATE,
        format="FLAC",
    )
    rpp_cum = tmp_path / "cumulative.rpp"
    rpp_cum.write_text(
        """<REAPER_PROJECT 0.1 "7.0" 0
  TEMPO 120 4 4
  <TRACK
    NAME "Audio"
    <ITEM
      POSITION 0
      LENGTH 0.25
      <SOURCE WAVE
        FILE "half.flac"
      >
    >
    <ITEM
      POSITION 0.5
      LENGTH 0.25
      <SOURCE WAVE
        FILE "half.flac"
      >
    >
    <ITEM
      POSITION 1.0
      LENGTH 0.25
      <SOURCE WAVE
        FILE "half.flac"
      >
    >
  >
>
""",
        encoding="utf-8",
    )
    read_frames = 0
    with pytest.raises(ParameterValidationError, match="exceed"):
        import_rpp(rpp_cum)
    # Only the first two valid clips were decoded; the third failed before load_wav
    assert read_frames == clip_limit * 2
