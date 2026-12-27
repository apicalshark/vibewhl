"""Tests for explicit track freeze, bounce, and optional disk stem caching."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl.assembly.session import Session
from vibewhl.cli import app as cli_app
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import EnvelopeFollower
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import PatternClip
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.faust_synths import Synth
from vibewhl.theory.meter import MeterChange, MeterMap

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class CountingSineInstrument:
    """Fast deterministic test instrument that counts render invocations."""

    def __init__(self, *, gain: float = 0.25, detune_hz: float = 0.0) -> None:
        self.gain = float(gain)
        self.detune_hz = float(detune_hz)
        self._render_calls = 0

    @property
    def render_calls(self) -> int:
        return self._render_calls

    def render(
        self,
        notes: list[NoteEvent],
        timeline: Timeline,
        duration_beats: float,
        **_: Any,
    ) -> AudioBuffer:
        self._render_calls += 1
        total = timeline.beats_to_samples(duration_beats)
        out = np.zeros((2, total), dtype=np.float32)
        for n in notes:
            start = timeline.beats_to_samples(float(n.start_beat))
            end = min(
                total, timeline.beats_to_samples(float(n.start_beat + n.duration_beats))
            )
            if end <= start:
                continue
            t = np.arange(end - start, dtype=np.float64) / float(SAMPLE_RATE)
            freq = 440.0 * (2.0 ** ((int(n.pitch) - 69) / 12.0)) + self.detune_hz
            amp = self.gain * (int(n.velocity) / 127.0)
            wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            out[0, start:end] += wave
            out[1, start:end] += wave * 0.95
        return AudioBuffer(out)


def _make_notes(pitches: list[int] | None = None) -> list[NoteEvent]:
    ps = pitches or [60, 64, 67, 72]
    return [
        NoteEvent(pitch=p, start_beat=float(i), duration_beats=0.8, velocity=100)
        for i, p in enumerate(ps)
    ]


def _make_two_track_session(
    *,
    bars: float = 2.0,
    bpm: float = 120.0,
    cache_dir: Path | None = None,
) -> tuple[Session, CountingSineInstrument, CountingSineInstrument]:
    session = Session(bpm=bpm, bars=bars, title="Freeze Test", cache_dir=cache_dir)
    lead_inst = CountingSineInstrument(gain=0.25)
    bass_inst = CountingSineInstrument(gain=0.30)
    session.add_aux("verb", fx=FXChain().reverb(room_size=0.4, mix=0.3))
    session.add_track(
        "lead",
        instrument=lead_inst,
        pattern=_make_notes([60, 64, 67, 72, 65, 69, 72, 76]),
        trim_db=-1.5,
        fader_db=-2.0,
        pan=-0.2,
        width=1.1,
        fx=FXChain().highpass(120.0).lowpass(6000.0),
        midi_fx=MidiFXChain().velocity_processor(scale=1.0),
        sends={"verb": -12.0},
    )
    session.add_track(
        "bass",
        instrument=bass_inst,
        pattern=_make_notes([36, 36, 41, 43, 36, 36, 43, 41]),
        fader_db=-3.0,
    )
    return session, lead_inst, bass_inst


def test_source_only_freeze_skips_assembly_and_matches_unfrozen(tmp_path: Path) -> None:
    ref_session, _, _ = _make_two_track_session()
    ref_session.tracks["lead"].fader_db = -5.5
    ref_session.tracks["lead"].pan = 0.35
    ref_session.tracks["lead"].width = 0.8
    ref_bundle = ref_session.render(tmp_path / "ref", bypass_mastering=True)
    ref_preview = ref_session.render_preview(
        bars=(1.0, 2.0), preroll_beats=2.0, master=False
    )

    session, lead_inst, _ = _make_two_track_session()
    lead = session.tracks["lead"]
    orig_inst = lead.instrument
    orig_fx = lead.fx
    orig_midi_fx = lead.midi_fx
    orig_clips = list(lead.clips)

    session.freeze_track("lead", mode="source_only")
    assert lead.is_frozen
    assert lead.freeze_mode == "source_only"
    assert lead.frozen_audio is not None
    assert lead.frozen_samples == session.total_samples
    assert lead_inst.render_calls == 1
    # Original fields are preserved losslessly.
    assert lead.instrument is orig_inst
    assert lead.fx is orig_fx
    assert lead.midi_fx is orig_midi_fx
    assert lead.clips == orig_clips

    # Edit mix strip settings after freezing.
    lead.fader_db = -5.5
    lead.pan = 0.35
    lead.width = 0.8

    orig_assemble = Session._assemble_track_source
    assembled_tracks: list[str] = []

    def _spy_assemble(
        self_sess: Session, track: Any, *args: Any, **kwargs: Any
    ) -> AudioBuffer:
        assembled_tracks.append(track.name)
        return orig_assemble(self_sess, track, *args, **kwargs)

    with patch.object(Session, "_assemble_track_source", _spy_assemble):
        frozen_bundle = session.render(tmp_path / "frozen", bypass_mastering=True)
        frozen_preview = session.render_preview(
            bars=(1.0, 2.0), preroll_beats=2.0, master=False
        )

    assert "lead" not in assembled_tracks
    assert "bass" in assembled_tracks
    assert lead_inst.render_calls == 1

    max_diff_full = float(np.max(np.abs(frozen_bundle.mix.data - ref_bundle.mix.data)))
    max_diff_prev = float(
        np.max(np.abs(frozen_preview.audio.data - ref_preview.audio.data))
    )
    assert max_diff_full < 1e-5
    assert max_diff_prev < 1e-5


def test_pre_fader_freeze_skips_assembly_and_fx_while_keeping_strip_live(
    tmp_path: Path,
) -> None:
    ref_session, _, _ = _make_two_track_session()
    ref_session.tracks["lead"].phase_invert = True
    ref_session.tracks["lead"].fader_db = -4.0
    ref_session.tracks["lead"].pan = 0.4
    ref_session.tracks["lead"].width = 0.7
    ref_session.tracks["lead"].sends = {"verb": -9.0}
    ref_session.tracks["lead"].volume_automation = AutomationLane(
        points=[AutomationPoint(0.0, 0.0), AutomationPoint(8.0, -6.0)]
    )
    ref_bundle = ref_session.render(tmp_path / "ref", bypass_mastering=True)
    ref_preview = ref_session.render_preview(bars=(0.5, 1.5), master=False)

    session, lead_inst, _ = _make_two_track_session()
    lead = session.tracks["lead"]
    lead.phase_invert = True
    session.freeze_track("lead", mode="pre_fader")
    assert lead.is_frozen
    assert lead.freeze_mode == "pre_fader"
    assert lead_inst.render_calls == 1

    # Post-insert strip edits must still apply live.
    lead.fader_db = -4.0
    lead.pan = 0.4
    lead.width = 0.7
    lead.sends = {"verb": -9.0}
    lead.volume_automation = AutomationLane(
        points=[AutomationPoint(0.0, 0.0), AutomationPoint(8.0, -6.0)]
    )

    fx_process_calls = 0
    orig_fx_process = lead.fx.process

    def _spy_fx_process(*args: Any, **kwargs: Any) -> AudioBuffer:
        nonlocal fx_process_calls
        fx_process_calls += 1
        return orig_fx_process(*args, **kwargs)

    orig_assemble = Session._assemble_track_source
    assembled_tracks: list[str] = []

    def _spy_assemble(
        self_sess: Session, track: Any, *args: Any, **kwargs: Any
    ) -> AudioBuffer:
        assembled_tracks.append(track.name)
        return orig_assemble(self_sess, track, *args, **kwargs)

    with (
        patch.object(Session, "_assemble_track_source", _spy_assemble),
        patch.object(lead.fx, "process", _spy_fx_process),
    ):
        frozen_bundle = session.render(tmp_path / "frozen", bypass_mastering=True)
        frozen_preview = session.render_preview(bars=(0.5, 1.5), master=False)

    assert "lead" not in assembled_tracks
    assert fx_process_calls == 0
    assert lead_inst.render_calls == 1

    max_diff_full = float(np.max(np.abs(frozen_bundle.mix.data - ref_bundle.mix.data)))
    max_diff_prev = float(
        np.max(np.abs(frozen_preview.audio.data - ref_preview.audio.data))
    )
    assert max_diff_full < 1e-5
    assert max_diff_prev < 1e-5


def test_pre_fader_freeze_disallows_unfrozen_fx_trigger_dependency() -> None:
    session, _, _ = _make_two_track_session()
    session.add_modulation(
        "track:lead.fx:1.cutoff_hz",
        EnvelopeFollower(attack_ms=5.0, release_ms=80.0),
        trigger="pre_fx:bass",
        depth=1200.0,
    )
    with pytest.raises(ValueError, match="unfrozen track"):
        session.freeze_track("lead", mode="pre_fader")

    # Once the trigger track is frozen, pre_fader freeze succeeds.
    session.freeze_track("bass", mode="source_only")
    session.freeze_track("lead", mode="pre_fader")
    assert session.tracks["lead"].freeze_mode == "pre_fader"


def test_unfreeze_restores_live_synthesis_and_reflects_edits(tmp_path: Path) -> None:
    session, lead_inst, _ = _make_two_track_session()
    session.freeze_track("lead")
    first = session.render(tmp_path / "frozen", bypass_mastering=True)
    assert lead_inst.render_calls == 1

    session.unfreeze_track("lead")
    assert not session.tracks["lead"].is_frozen
    assert session.tracks["lead"].freeze_mode is None

    # Mutate synth parameter and notes; next render must re-synthesize with new sound.
    lead_inst.detune_hz = 120.0
    session.tracks["lead"].clips = [
        PatternClip(
            pattern=Pattern(notes=_make_notes([72, 76, 79, 84])), start_beat=0.0
        )
    ]
    second = session.render(tmp_path / "unfrozen", bypass_mastering=True)
    assert lead_inst.render_calls == 2
    assert (
        float(np.max(np.abs(second.stems["lead"].data - first.stems["lead"].data)))
        > 1e-2
    )


def test_freeze_tracks_and_unfreeze_tracks_batch() -> None:
    session, lead_inst, bass_inst = _make_two_track_session()
    frozen = session.freeze_tracks()
    assert len(frozen) == 2
    assert all(t.is_frozen for t in session.tracks.values())
    assert lead_inst.render_calls == 1
    assert bass_inst.render_calls == 1

    info = session.inspect()
    assert info["tracks"]["lead"]["is_frozen"] is True
    assert info["tracks"]["lead"]["freeze_mode"] == "source_only"
    assert "[F]" in session.inspect_text()

    session.unfreeze_tracks(["lead"])
    assert not session.tracks["lead"].is_frozen
    assert session.tracks["bass"].is_frozen


def test_bounce_track_in_place_source_only_and_pre_fader(tmp_path: Path) -> None:
    # 1. source_only in-place bounce
    ref_sess, _, _ = _make_two_track_session()
    ref_bundle = ref_sess.render(tmp_path / "ref_src", bypass_mastering=True)

    sess, lead_inst, _ = _make_two_track_session()
    bounced = sess.bounce_track("lead", mode="source_only", in_place=True)
    assert bounced is sess.tracks["lead"]
    assert bounced.audio is not None
    assert bounced.instrument is None
    assert bounced.midi_fx is None
    assert bounced.clips == []
    assert bounced.fx is not None
    assert not bounced.is_frozen
    assert lead_inst.render_calls == 1

    bounced_bundle = sess.render(tmp_path / "bounced_src", bypass_mastering=True)
    assert lead_inst.render_calls == 1
    assert float(np.max(np.abs(bounced_bundle.mix.data - ref_bundle.mix.data))) < 1e-5

    # 2. pre_fader in-place bounce
    sess2, lead_inst2, _ = _make_two_track_session()
    sess2.tracks["lead"].phase_invert = True
    ref_sess2, _, _ = _make_two_track_session()
    ref_sess2.tracks["lead"].phase_invert = True
    ref_bundle2 = ref_sess2.render(tmp_path / "ref_pre", bypass_mastering=True)

    bounced2 = sess2.bounce_track("lead", mode="pre_fader", in_place=True)
    assert bounced2.audio is not None
    assert bounced2.instrument is None
    assert bounced2.fx is None
    assert bounced2.trim_db == 0.0
    assert bounced2.phase_invert is False
    assert lead_inst2.render_calls == 1

    bounced_bundle2 = sess2.render(tmp_path / "bounced_pre", bypass_mastering=True)
    assert lead_inst2.render_calls == 1
    assert float(np.max(np.abs(bounced_bundle2.mix.data - ref_bundle2.mix.data))) < 1e-5


def test_bounce_track_to_new_track_preserves_original(tmp_path: Path) -> None:
    sess, lead_inst, _ = _make_two_track_session()
    orig_lead = sess.tracks["lead"]
    new_track = sess.bounce_track(
        "lead", mode="pre_fader", in_place=False, new_name="lead_audio"
    )
    assert new_track.name == "lead_audio"
    assert "lead_audio" in sess.tracks
    assert new_track.audio is not None
    assert new_track.instrument is None
    assert new_track.fx is None
    assert new_track.fader_db == orig_lead.fader_db
    # Original track remains completely intact.
    assert orig_lead.instrument is lead_inst
    assert orig_lead.fx is not None
    assert len(orig_lead.clips) == 1

    # Duplicate target name raises ValueError.
    with pytest.raises(ValueError, match="already exists"):
        sess.bounce_track("lead", in_place=False, new_name="lead_audio")

    # Muting original and rendering bounced produces identical stem.
    orig_lead.mute = True
    bounced_bundle = sess.render(tmp_path / "new_track", bypass_mastering=True)
    assert float(np.max(np.abs(bounced_bundle.stems["lead_audio"].data))) > 0.0


def test_pre_fx_sidechain_trigger_works_when_trigger_track_frozen(
    tmp_path: Path,
) -> None:
    ref_sess, _, _ = _make_two_track_session()
    ref_sess.add_sidechain(
        target="lead",
        trigger="bass",
        trigger_tap="pre_fx",
        threshold_db=-24.0,
        ratio=4.0,
    )
    ref_bundle = ref_sess.render(tmp_path / "ref_sc", bypass_mastering=True)

    sess, _, bass_inst = _make_two_track_session()
    sess.add_sidechain(
        target="lead",
        trigger="bass",
        trigger_tap="pre_fx",
        threshold_db=-24.0,
        ratio=4.0,
    )
    sess.freeze_track("bass", mode="source_only")
    assert bass_inst.render_calls == 1

    orig_assemble = Session._assemble_track_source
    assembled: list[str] = []

    def _spy(self_sess: Session, track: Any, *args: Any, **kwargs: Any) -> AudioBuffer:
        assembled.append(track.name)
        return orig_assemble(self_sess, track, *args, **kwargs)

    with patch.object(Session, "_assemble_track_source", _spy):
        frozen_bundle = sess.render(tmp_path / "frozen_sc", bypass_mastering=True)

    assert "bass" not in assembled
    assert bass_inst.render_calls == 1
    assert float(np.max(np.abs(frozen_bundle.mix.data - ref_bundle.mix.data))) < 1e-5


def test_disk_cache_reuse_invalidation_and_corrupt_recovery(tmp_path: Path) -> None:
    cache_dir = tmp_path / "freeze_cache"

    # First session populates disk cache.
    s1, lead1, _ = _make_two_track_session(cache_dir=cache_dir)
    s1.freeze_track("lead", mode="source_only")
    assert lead1.render_calls == 1
    wav_path = s1.tracks["lead"].freeze_cache_path
    assert wav_path is not None and wav_path.is_file()
    meta_path = s1.tracks["lead"].freeze_state.metadata_path
    assert meta_path is not None and meta_path.is_file()
    assert sf.info(str(wav_path)).subtype == "FLOAT"

    # Second fresh session with identical source inputs reuses disk cache (0 synth calls).
    s2, lead2, _ = _make_two_track_session(cache_dir=cache_dir)
    s2.freeze_track("lead", mode="source_only")
    assert lead2.render_calls == 0
    assert s2.tracks["lead"].freeze_cache_path == wav_path
    assert (
        float(
            np.max(
                np.abs(
                    s2.tracks["lead"].frozen_audio.data
                    - s1.tracks["lead"].frozen_audio.data
                )
            )
        )
        == 0.0
    )

    # Corrupting cached WAV triggers clean regeneration instead of crashing.
    wav_path.write_bytes(b"not a valid wav file")
    s3, lead3, _ = _make_two_track_session(cache_dir=cache_dir)
    s3.freeze_track("lead", mode="source_only")
    assert lead3.render_calls == 1
    assert sf.info(str(wav_path)).subtype == "FLOAT"

    # Changing tempo invalidates fingerprint and writes a new cached stem.
    s4, lead4, _ = _make_two_track_session(bpm=132.0, cache_dir=cache_dir)
    s4.freeze_track("lead", mode="source_only")
    assert lead4.render_calls == 1
    assert s4.tracks["lead"].freeze_cache_path != wav_path


def test_cli_render_reuses_disk_cached_frozen_stem_and_regenerates_on_change(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cli_cache"
    out_dir = tmp_path / "cli_out"
    counter_file = tmp_path / "synth_calls.json"
    script_path = tmp_path / "song.py"

    def _write_song(*, bpm: float, fader_db: float, pitch: int) -> None:
        script_path.write_text(
            f"""
import json
from pathlib import Path
import numpy as np
from vibewhl import AudioBuffer, NoteEvent, SAMPLE_RATE, Session

COUNTER = Path({str(counter_file)!r})

class TrackedSynth:
    def __init__(self, gain=0.2):
        self.gain = gain

    def render(self, notes, timeline, duration_beats, **_):
        count = json.loads(COUNTER.read_text())["calls"] if COUNTER.exists() else 0
        COUNTER.write_text(json.dumps({{"calls": count + 1}}))
        total = timeline.beats_to_samples(duration_beats)
        out = np.zeros((2, total), dtype=np.float32)
        for n in notes:
            s = timeline.beats_to_samples(float(n.start_beat))
            e = min(total, timeline.beats_to_samples(float(n.start_beat + n.duration_beats)))
            t = np.arange(max(0, e - s), dtype=np.float64) / float(SAMPLE_RATE)
            freq = 440.0 * (2.0 ** ((int(n.pitch) - 69) / 12.0))
            w = (self.gain * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            out[0, s:e] += w
            out[1, s:e] += w
        return AudioBuffer(out)

session = Session(bpm={bpm}, bars=1.0, cache_dir={str(cache_dir)!r})
session.add_track(
    "lead",
    instrument=TrackedSynth(),
    pattern=[NoteEvent(pitch={pitch}, start_beat=0.0, duration_beats=2.0, velocity=100)],
    fader_db={fader_db},
)
session.freeze_track("lead")
session.render(Path({str(out_dir)!r}), bypass_mastering=True)
""".lstrip(),
            encoding="utf-8",
        )

    runner = CliRunner()

    # Run 1: synthesizes and populates disk cache.
    _write_song(bpm=120.0, fader_db=-2.0, pitch=60)
    res1 = runner.invoke(cli_app, ["render", str(script_path)])
    assert res1.exit_code == 0, _ANSI_RE.sub("", res1.output)
    assert json.loads(counter_file.read_text())["calls"] == 1

    # Run 2: mix-only tweak (fader_db changed) -> reuses disk cache, 0 new synth calls.
    _write_song(bpm=120.0, fader_db=-6.0, pitch=60)
    res2 = runner.invoke(cli_app, ["render", str(script_path)])
    assert res2.exit_code == 0, _ANSI_RE.sub("", res2.output)
    assert json.loads(counter_file.read_text())["calls"] == 1

    # Run 3: source note changed -> regenerates cache.
    _write_song(bpm=120.0, fader_db=-6.0, pitch=67)
    res3 = runner.invoke(cli_app, ["render", str(script_path)])
    assert res3.exit_code == 0, _ANSI_RE.sub("", res3.output)
    assert json.loads(counter_file.read_text())["calls"] == 2

    # Run 4: tempo changed -> regenerates cache.
    _write_song(bpm=128.0, fader_db=-6.0, pitch=67)
    res4 = runner.invoke(cli_app, ["render", str(script_path)])
    assert res4.exit_code == 0, _ANSI_RE.sub("", res4.output)
    assert json.loads(counter_file.read_text())["calls"] == 3


def test_validate_and_auto_refresh_on_timeline_and_cache_staleness(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "stale_cache"
    session, lead_inst, _ = _make_two_track_session(
        bars=2.0, bpm=120.0, cache_dir=cache_dir
    )
    session.freeze_track("lead")
    assert lead_inst.render_calls == 1
    assert session.validate().warnings == []

    # Deleting cache file triggers missing_freeze_cache warning.
    cache_path = session.tracks["lead"].freeze_cache_path
    assert cache_path is not None
    cache_path.unlink()
    rep_missing = session.validate()
    assert any(w.code == "missing_freeze_cache" for w in rep_missing.warnings)

    # Re-freeze, then change timeline bars -> stale_frozen_track warning + auto-refresh on render.
    session.freeze_track("lead")
    session.bars = 3.0
    rep_bars = session.validate()
    assert any(w.code == "stale_frozen_track" for w in rep_bars.warnings)

    with pytest.warns(UserWarning, match="out of sync"):
        bundle = session.render(tmp_path / "refreshed_bars", bypass_mastering=True)
    assert bundle.stems["lead"].num_samples == session.total_samples
    assert session.tracks["lead"].frozen_samples == session.total_samples

    # Changing tempo_points or meter_map also flags stale_frozen_track and refreshes on preview.
    session.tempo_points = [(0.0, 120.0), (4.0, 140.0)]
    assert any(w.code == "stale_frozen_track" for w in session.validate().warnings)
    with pytest.warns(UserWarning, match="out of sync"):
        session.render_preview(bars=(0.0, 1.0), master=False)
    assert session.tracks["lead"].frozen_samples == session.total_samples

    session.meter_map = MeterMap(
        changes=[MeterChange(bar=0, numerator=3, denominator=4)]
    )
    assert any(w.code == "stale_frozen_track" for w in session.validate().warnings)


def test_faust_synth_freeze_matches_unfrozen_within_tolerance(tmp_path: Path) -> None:
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=96),
        NoteEvent(pitch=64, start_beat=2.0, duration_beats=1.5, velocity=96),
    ]
    ref = Session(bpm=120.0, bars=1.0)
    ref.add_track("lead", instrument=Synth("pluck"), pattern=notes, fader_db=-4.0)
    ref_bundle = ref.render(tmp_path / "faust_ref", bypass_mastering=True)

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("lead", instrument=Synth("pluck"), pattern=notes, fader_db=0.0)
    sess.freeze_track("lead", mode="source_only")
    sess.tracks["lead"].fader_db = -4.0

    with patch.object(
        Session,
        "_assemble_track_source",
        side_effect=AssertionError("should not synthesize"),
    ):
        frozen_bundle = sess.render(tmp_path / "faust_frozen", bypass_mastering=True)

    assert float(np.max(np.abs(frozen_bundle.mix.data - ref_bundle.mix.data))) < 1e-5


def test_freeze_fingerprint_invalidates_on_callable_modulators_and_custom_objects(
    tmp_path: Path,
) -> None:
    import os

    from vibewhl.assembly._session_freeze import track_freeze_fingerprint
    from vibewhl.core.freeze import FREEZE_CACHE_VERSION, _serialize_value
    from vibewhl.core.modulation import LFO, MacroKnob, MacroRoute

    assert FREEZE_CACHE_VERSION == 7

    # 1. Callable dataclass (LFO) and callable public-__dict__ object (MacroKnob)
    lfo_a = LFO(waveform="sine", rate_hz=2.0, depth=0.5)
    lfo_b = LFO(waveform="sine", rate_hz=4.0, depth=0.5)
    assert callable(lfo_a)
    assert _serialize_value(lfo_a) != _serialize_value(lfo_b)

    macro_a = MacroKnob(
        name="cutoff",
        value=0.25,
        routes=[
            MacroRoute(target="fx.filter.cutoff", min_value=200.0, max_value=8000.0)
        ],
    )
    macro_b = MacroKnob(
        name="cutoff",
        value=0.75,
        routes=[
            MacroRoute(target="fx.filter.cutoff", min_value=200.0, max_value=8000.0)
        ],
    )
    assert _serialize_value(macro_a) != _serialize_value(macro_b)

    # 2. Custom non-dataclass object: deterministic, no heap address (0x...), sensitive to mutation
    class _CustomState:
        def __init__(self, gain: float) -> None:
            self.gain = gain

    obj1 = _CustomState(0.5)
    obj2 = _CustomState(0.5)
    obj3 = _CustomState(0.9)
    ser1 = _serialize_value(obj1)
    ser2 = _serialize_value(obj2)
    ser3 = _serialize_value(obj3)
    assert ser1 == ser2
    assert ser1 != ser3
    assert "0x" not in str(ser1)

    # 3. File-backed asset path: os.utime() preserves fingerprint; 1-byte content change invalidates it
    wav_path = tmp_path / "asset.wav"
    AudioBuffer(np.zeros((2, 4800), dtype=np.float32)).save_wav(wav_path)

    class _PathBackedInstrument:
        def __init__(self, asset_path: Path) -> None:
            self.asset_path = asset_path

        def render(self, *_args: Any, **_kwargs: Any) -> AudioBuffer:
            return AudioBuffer.silence(4800)

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track(
        "asset_track",
        instrument=_PathBackedInstrument(wav_path),
        pattern=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96)],
    )
    track = sess.tracks["asset_track"]

    fp_initial = track_freeze_fingerprint(sess, track, "source_only")
    stat_before = wav_path.stat()
    os.utime(wav_path, (stat_before.st_atime + 10.0, stat_before.st_mtime + 10.0))
    fp_after_utime = track_freeze_fingerprint(sess, track, "source_only")
    assert fp_after_utime == fp_initial

    raw_bytes = bytearray(wav_path.read_bytes())
    raw_bytes[-1] ^= 0x01
    wav_path.write_bytes(bytes(raw_bytes))
    fp_after_byte_flip = track_freeze_fingerprint(sess, track, "source_only")
    assert fp_after_byte_flip != fp_initial


def test_freeze_serializer_depth_cycles_shared_refs_and_fx_containers() -> None:
    from vibewhl.assembly._session_freeze import track_freeze_fingerprint
    from vibewhl.core.freeze import (
        FreezeSerializationError,
        _serialize_value,
    )
    from vibewhl.fx._stage_meta import ParallelFX
    from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain
    from vibewhl.fx.modular import FrequencySplitFX, MidSideFX

    # 1. Shared sibling references are serialized fully (not falsely marked as cycles)
    shared = {"gain": 0.5, "cutoff": 1200.0}
    serialized_shared = _serialize_value({"a": shared, "b": shared})
    assert serialized_shared["a"] == {"cutoff": 1200.0, "gain": 0.5}
    assert serialized_shared["b"] == {"cutoff": 1200.0, "gain": 0.5}

    # 2. Cyclic references emit deterministic cycle markers without infinite recursion
    cyclic: dict[str, Any] = {"name": "root"}
    cyclic["self"] = cyclic
    serialized_cyclic = _serialize_value(cyclic)
    assert serialized_cyclic["name"] == "root"
    assert serialized_cyclic["self"]["cycle"] is True

    # 3. Excessive nesting depth raises FreezeSerializationError instead of silent truncation
    deep: Any = 1
    for _ in range(70):
        deep = [deep]
    with pytest.raises(FreezeSerializationError):
        _serialize_value(deep)

    # 4. AudioEffectRack, FrequencySplitFX, MidSideFX, ParallelFX implement FreezeSerializable
    def _make_session_with_fx(fx_chain: FXChain) -> tuple[Session, str]:
        s = Session(bpm=120.0, bars=1.0)
        s.add_track("t", audio=AudioBuffer.silence(4800), fx=fx_chain)
        return s, track_freeze_fingerprint(s, s.tracks["t"], "pre_fader")

    # AudioEffectRack
    rack = AudioEffectRack(
        chains=[EffectChain("c1", FXChain().gain(1.0))],
        post_fx=FXChain().highpass(80.0),
    )
    _, fp_rack_1 = _make_session_with_fx(FXChain().add_stage(rack, name="rack"))
    rack.chains[0].gain_db = -3.0
    _, fp_rack_2 = _make_session_with_fx(FXChain().add_stage(rack, name="rack"))
    assert fp_rack_1 != fp_rack_2

    # FrequencySplitFX
    fsplit = FrequencySplitFX(
        [250.0], chains=[FXChain().gain(0.0), FXChain().gain(1.0)]
    )
    _, fp_fs_1 = _make_session_with_fx(FXChain().add_stage(fsplit, name="fsplit"))
    fsplit._weights[1] = 0.5
    _, fp_fs_2 = _make_session_with_fx(FXChain().add_stage(fsplit, name="fsplit"))
    assert fp_fs_1 != fp_fs_2

    # MidSideFX
    ms = MidSideFX(mid_chain=FXChain().gain(0.0), side_chain=FXChain().gain(0.0))
    _, fp_ms_1 = _make_session_with_fx(FXChain().add_stage(ms, name="ms"))
    ms.side_gain_db = 2.0
    _, fp_ms_2 = _make_session_with_fx(FXChain().add_stage(ms, name="ms"))
    assert fp_ms_1 != fp_ms_2

    # ParallelFX
    par = ParallelFX([FXChain().gain(0.0), FXChain().gain(1.0)], weights=[0.5, 0.5])
    _, fp_par_1 = _make_session_with_fx(FXChain().add_stage(par, name="par"))
    par.weights[0] = 0.25
    _, fp_par_2 = _make_session_with_fx(FXChain().add_stage(par, name="par"))
    assert fp_par_1 != fp_par_2


def test_pre_fader_freeze_preserves_sidechain_only_fx_triggers(tmp_path: Path) -> None:
    """Pre-fader freeze, bounce_track, and bounce_in_place preserve incoming sidechain_only FX triggers."""
    from vibewhl.assembly._session_freeze import (
        find_pre_fader_trigger_deps,
        track_freeze_fingerprint,
    )
    from vibewhl.assembly._session_models import SendRoute
    from vibewhl.core.errors import ParameterValidationError

    n = 48000
    t = np.arange(n, dtype=np.float32) / 48000.0
    key_wave = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32) * 0.8
    pad_wave = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32) * 0.4
    key_buf = AudioBuffer(np.vstack([key_wave, key_wave]))
    pad_buf = AudioBuffer(np.vstack([pad_wave, pad_wave]))

    def _make_session(*, send_gain_db: float = 0.0, send_mute: bool = False) -> Session:
        s = Session(bpm=120.0, bars=0.5)
        s.add_track(
            "key",
            AudioBuffer(key_buf.data.copy()),
            mute=True,
            sends=[
                SendRoute(
                    target="pad",
                    gain_db=send_gain_db,
                    sidechain_only=True,
                    mute=send_mute,
                )
            ],
        )
        s.add_track(
            "pad",
            AudioBuffer(pad_buf.data.copy()),
            fx=FXChain().sidechain_duck(threshold_db=-24.0, ratio=8.0, release_ms=40.0),
        )
        return s

    # 1. Dependency discovery & unfrozen guard
    s_live = _make_session()
    assert find_pre_fader_trigger_deps(s_live, "pad") == ["key"]
    with pytest.raises(ParameterValidationError, match="unfrozen track"):
        s_live.freeze_track("pad", mode="pre_fader")

    # 2. Live vs frozen parity via freeze_tracks (topological ordering)
    live_res = s_live.render(tmp_path / "live", bypass_mastering=True)
    s_frozen = _make_session()
    s_frozen.freeze_tracks(["pad", "key"], mode="pre_fader")
    frozen_res = s_frozen.render(tmp_path / "frozen", bypass_mastering=True)
    assert np.allclose(frozen_res.mix.data, live_res.mix.data, atol=1e-4)
    assert float(np.max(np.abs(frozen_res.mix.data[:, 4800:]))) < 0.30

    # 3. Fingerprint invalidates when sidechain_only send gain changes
    fp1 = track_freeze_fingerprint(s_frozen, s_frozen.tracks["pad"], "pre_fader")
    s_frozen.tracks["key"].sends[0].gain_db = -18.0  # type: ignore[index]
    fp2 = track_freeze_fingerprint(s_frozen, s_frozen.tracks["pad"], "pre_fader")
    assert fp1 != fp2

    # 4. Muted sidechain_only send is ignored (no dep, no ducking)
    s_muted = _make_session(send_mute=True)
    assert find_pre_fader_trigger_deps(s_muted, "pad") == []
    s_muted.freeze_track("pad", mode="pre_fader")
    assert float(np.max(np.abs(s_muted.tracks["pad"].frozen_audio.data))) > 0.35

    # 5. bounce_in_place(include_fx=True) matches live ducked render
    s_bip = _make_session()
    s_bip.freeze_track("key", mode="pre_fader")
    clip = s_bip.bounce_in_place("pad", include_fx=True, keep_source=True)
    assert np.allclose(clip.source.data, live_res.mix.data, atol=1e-4)

    # 6. Bus sending sidechain_only=True into a pre_fader frozen track raises ParameterValidationError
    s_bus = Session(bpm=120.0, bars=0.5)
    s_bus.add_bus(
        "drums",
        sends=[SendRoute(target="pad", gain_db=0.0, sidechain_only=True)],
    )
    s_bus.add_track("kick", AudioBuffer(key_buf.data.copy()), bus="drums")
    s_bus.add_track(
        "pad",
        AudioBuffer(pad_buf.data.copy()),
        fx=FXChain().sidechain_duck(threshold_db=-24.0, ratio=8.0, release_ms=40.0),
    )
    with pytest.raises(ParameterValidationError, match="buses cannot be frozen"):
        s_bus.freeze_track("pad", mode="pre_fader")


def test_freeze_fingerprint_v7_articulation_overlap_modulators_and_transitive_mod_routes(
    tmp_path: Path,
) -> None:
    """Wave 1 Task 8: FREEZE_CACHE_VERSION=7 covers articulation, overlap_mode, modulators, and mod chains."""
    from vibewhl.assembly._session_freeze import track_freeze_fingerprint
    from vibewhl.assembly._session_models import ModulationRoute
    from vibewhl.core.articulation import ArticulationMap, ArticulationRule
    from vibewhl.core.freeze import FREEZE_CACHE_VERSION
    from vibewhl.core.modulation import LFO

    assert FREEZE_CACHE_VERSION == 7

    # 1. Disk-cache invalidation for Track.articulation_map & NoteEvent.articulation
    cache_dir = tmp_path / "art_cache"
    note_a = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=1.0,
        velocity=100,
        articulation="legato",
    )
    s1 = Session(bpm=120.0, bars=1.0, cache_dir=cache_dir)
    inst1 = CountingSineInstrument()
    s1.add_track(
        "lead",
        instrument=inst1,
        pattern=[note_a],
        articulation_map=ArticulationMap(
            rules={"legato": ArticulationRule(name="legato", duration_scale=1.05)}
        ),
    )
    s1.freeze_track("lead")
    assert inst1.render_calls == 1

    # Same articulation -> disk cache hit
    s2 = Session(bpm=120.0, bars=1.0, cache_dir=cache_dir)
    inst2 = CountingSineInstrument()
    s2.add_track(
        "lead",
        instrument=inst2,
        pattern=[note_a],
        articulation_map=ArticulationMap(
            rules={"legato": ArticulationRule(name="legato", duration_scale=1.05)}
        ),
    )
    s2.freeze_track("lead")
    assert inst2.render_calls == 0

    # Mutate Track.articulation_map -> cache miss
    s3 = Session(bpm=120.0, bars=1.0, cache_dir=cache_dir)
    inst3 = CountingSineInstrument()
    s3.add_track(
        "lead",
        instrument=inst3,
        pattern=[note_a],
        articulation_map=ArticulationMap(
            rules={"legato": ArticulationRule(name="legato", duration_scale=0.5)}
        ),
    )
    s3.freeze_track("lead")
    assert inst3.render_calls == 1

    # Mutate NoteEvent.articulation -> cache miss (via NoteEvent.model_fields)
    note_b = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=1.0,
        velocity=100,
        articulation="staccato",
    )
    s4 = Session(bpm=120.0, bars=1.0, cache_dir=cache_dir)
    inst4 = CountingSineInstrument()
    s4.add_track(
        "lead",
        instrument=inst4,
        pattern=[note_b],
        articulation_map=ArticulationMap(
            rules={"legato": ArticulationRule(name="legato", duration_scale=0.5)}
        ),
    )
    s4.freeze_track("lead")
    assert inst4.render_calls == 1

    # 2. Track.overlap_mode invalidates fingerprint
    s_ov = Session(bpm=120.0, bars=1.0)
    s_ov.add_track("t", audio=AudioBuffer.silence(4800), overlap_mode="crossfade")
    fp_cf = track_freeze_fingerprint(s_ov, s_ov.tracks["t"], "pre_fader")
    s_ov.tracks["t"].overlap_mode = "sum"
    fp_sum = track_freeze_fingerprint(s_ov, s_ov.tracks["t"], "pre_fader")
    assert fp_cf != fp_sum

    # 3. String-referenced session.modulators + multi-hop mod chain + isolation
    s_mod = Session(bpm=120.0, bars=1.0)
    s_mod.modulators["lfo_a"] = LFO(waveform="sine", rate_hz=1.0, depth=0.5)
    s_mod.modulators["lfo_b"] = LFO(waveform="sine", rate_hz=2.0, depth=0.5)
    s_mod.modulators["lfo_unrelated"] = LFO(waveform="sine", rate_hz=3.0, depth=0.5)
    s_mod.add_track(
        "synth",
        audio=AudioBuffer.silence(4800),
        fx=FXChain().lowpass(cutoff_hz=1000.0),
    )
    # Multi-hop: lfo_a -> mod:lfo_b.depth -> track:synth.fx:0.cutoff_hz
    s_mod.modulations.append(
        ModulationRoute(source="lfo_a", target="mod:lfo_b.depth", depth=0.5)
    )
    s_mod.modulations.append(
        ModulationRoute(
            source="lfo_b", target="track:synth.fx:0.cutoff_hz", depth=500.0
        )
    )
    fp_m1 = track_freeze_fingerprint(s_mod, s_mod.tracks["synth"], "pre_fader")

    # Mutating unrelated modulator leaves fingerprint unchanged
    s_mod.modulators["lfo_unrelated"].rate_hz = 9.0  # type: ignore[union-attr]
    fp_m_unrel = track_freeze_fingerprint(s_mod, s_mod.tracks["synth"], "pre_fader")
    assert fp_m_unrel == fp_m1

    # Mutating upstream lfo_a invalidates synth fingerprint transitively
    s_mod.modulators["lfo_a"].rate_hz = 4.0  # type: ignore[union-attr]
    fp_m2 = track_freeze_fingerprint(s_mod, s_mod.tracks["synth"], "pre_fader")
    assert fp_m2 != fp_m1

    # 4. Cyclic okind=="mod" graph terminates deterministically
    s_mod.modulations.append(
        ModulationRoute(source="lfo_b", target="mod:lfo_a.rate_hz", depth=0.25)
    )
    fp_cyc1 = track_freeze_fingerprint(s_mod, s_mod.tracks["synth"], "pre_fader")
    fp_cyc2 = track_freeze_fingerprint(s_mod, s_mod.tracks["synth"], "pre_fader")
    assert fp_cyc1 == fp_cyc2
