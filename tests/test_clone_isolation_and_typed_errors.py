"""Tests for Solution #13 (clone, deepcopy, attachment isolation) and Solution #14 (typed errors, eager mix guards)."""

from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import vibewhl
from vibewhl import (
    AudioBuffer,
    AudioClip,
    AutomationLane,
    Bus,
    FXChain,
    MissingDependencyError,
    NoteEvent,
    ParameterValidationError,
    Pattern,
    PatternClip,
    Playlist,
    SendRoute,
    Session,
    SessionValidationError,
    SidechainRoute,
    Track,
    VibewhlError,
)
from vibewhl.assembly._session_models import VCAGroup
from vibewhl.assets import OfflineAssetError
from vibewhl.cli import _map_exception_to_cli_error
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import LFO, MacroRouteDisabledError
from vibewhl.core.validation import ValidationReport
from vibewhl.fx._stage_meta import ParallelFX
from vibewhl.instruments.sfz import SFZInstrument, SFZRegion
from vibewhl.instruments.soundfont import SoundFont


def _sine(freq: float = 440.0, duration_s: float = 0.25) -> AudioBuffer:
    n = round(SAMPLE_RATE * duration_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


# =============================================================================
# Solution #13: Explicit clone(), __deepcopy__(), and attachment isolation
# =============================================================================


class TestFXCloneAndDeepcopy:
    def test_fxstage_fresh_stage_and_clone_rebuild_pedalboard_plugin(self) -> None:
        chain = FXChain().delay(delay_seconds=0.05, feedback=0.6, mix=0.5)
        stage = chain.stages[0]
        stage.stream_safe = True

        fresh = stage.fresh_stage()
        cloned = stage.clone()
        deep = copy.deepcopy(stage)

        assert fresh.processor is not stage.processor
        assert cloned.processor is not stage.processor
        assert deep.processor is not stage.processor
        assert fresh.stream_safe is True
        assert cloned.stream_safe is True
        assert deep.stream_safe is True

        # Processing audio through the original plugin must NOT leak delay tail
        # into the cloned plugin's internal DSP buffer.
        impulse = _sine(440.0, 0.1)
        silence = AudioBuffer.silence(round(0.1 * SAMPLE_RATE))
        _ = stage.processor.process(impulse.data.copy(), SAMPLE_RATE, reset=False)
        out_orig = stage.processor.process(
            silence.data.copy(), SAMPLE_RATE, reset=False
        )
        out_clone = cloned.processor.process(
            silence.data.copy(), SAMPLE_RATE, reset=False
        )
        assert float(np.max(np.abs(out_orig))) > 1e-3
        assert float(np.max(np.abs(out_clone))) < 1e-6

    def test_parallel_fx_clone_and_fresh_stage_isolate_branches_and_weights(
        self,
    ) -> None:
        b1 = FXChain().lowpass(1200.0)
        b2 = FXChain().highpass(400.0)
        par = ParallelFX([b1, b2], weights=[0.7, 0.3])

        par_clone = par.clone()
        assert par_clone is not par
        assert par_clone.chains[0] is not b1
        assert par_clone.chains[1] is not b2
        par_clone.weights[0] = 0.1
        par_clone.chains[0].set_stage_param(0, "cutoff_hz", 500.0)
        assert par.weights[0] == pytest.approx(0.7)
        assert b1.stages[0].params["cutoff_hz"] == pytest.approx(1200.0)

        chain = FXChain().parallel([b1, b2], weights=[0.7, 0.3])
        stage = chain.stages[0]
        fresh = stage.fresh_stage({"weight_0": 0.25})
        assert fresh.processor is not stage.processor
        assert fresh.processor.weights[0] == pytest.approx(0.25)
        assert stage.processor.weights[0] == pytest.approx(0.7)

    def test_fxchain_clone_and_deepcopy_are_independent(self) -> None:
        orig = FXChain().lowpass(2000.0).gain(-3.0)
        cloned = orig.clone()
        deep = copy.deepcopy(orig)

        assert cloned is not orig
        assert cloned.stages[0] is not orig.stages[0]
        assert cloned.stages[0].processor is not orig.stages[0].processor
        cloned.set_stage_param(0, "cutoff_hz", 600.0)
        cloned.reverb(mix=0.4)
        deep.set_stage_param(1, "gain_db", 6.0)

        assert len(orig.stages) == 2
        assert orig.stages[0].params["cutoff_hz"] == pytest.approx(2000.0)
        assert orig.stages[1].params["gain_db"] == pytest.approx(-3.0)


class TestMidiFXAndInstrumentCloning:
    def test_midi_fx_stage_and_chain_clone(self) -> None:
        chain = MidiFXChain().arpeggiator(mode="up", rate_beats=0.25)
        stage_clone = chain.stages[0].clone()
        assert stage_clone is not chain.stages[0]
        stage_clone.set_param("mode", "down")
        assert chain.stages[0].params["mode"] == "up"

        chain_clone = chain.clone()
        assert chain_clone is not chain
        chain_clone.stages[0].set_param("mode", "random")
        chain_clone.transpose(semitones=12)
        assert len(chain.stages) == 1
        assert chain.stages[0].params["mode"] == "up"

    def test_soundfont_clone_allocates_fresh_lock_and_uninitialized_fs_handles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        import vibewhl.instruments.soundfont as sf_mod

        sf = SoundFont.__new__(SoundFont)
        sf.sf2_path = Path("/tmp/nonexistent_test.sf2")
        sf.backend = "meltysynth"
        sf.programs = {0: 5}
        sf.banks = {0: 1}
        sf.gain = 0.8
        sf._fs_synth = object()  # simulate an initialized native handle
        sf._fs_sfid = 42
        sf._fs_finalizer = object()
        sf._fs_lock = threading.Lock()
        sentinel_sf = object()
        sf._sf = sentinel_sf

        cached_calls: list[str] = []

        def _fake_cached(path_str: str) -> object:
            cached_calls.append(path_str)
            return sentinel_sf

        monkeypatch.setattr(sf_mod, "_load_meltysynth_cached", _fake_cached)

        cloned = sf.clone()
        assert cloned is not sf
        assert cloned.sf2_path == sf.sf2_path
        assert cloned.backend == sf.backend
        assert cloned.gain == pytest.approx(0.8)
        assert cloned.programs == {0: 5}
        assert cloned.programs is not sf.programs
        assert cloned.banks == {0: 1}
        assert cloned.banks is not sf.banks
        assert cloned._fs_lock is not sf._fs_lock
        assert cloned._fs_synth is None
        assert cloned._fs_sfid is None
        assert cloned._fs_finalizer is None
        assert cloned._sf is sentinel_sf
        assert cached_calls == [str(sf.sf2_path)]

        cloned.programs[0] = 99
        assert sf.programs[0] == 5

    def test_sfz_instrument_clone_copies_regions_and_clears_sample_caches(self) -> None:
        sfz = SFZInstrument.__new__(SFZInstrument)
        sfz.sfz_path = Path("/tmp/test_patch.sfz")
        sfz.root_dir = Path("/tmp")
        sfz.gain = 0.75
        sfz.default_release_s = 0.2
        sfz.max_polyphony = 32
        sfz.regions = [
            SFZRegion(sample="kick.wav", lokey=36, hikey=36, pitch_keycenter=36)
        ]
        sfz._sample_cache = {Path("/tmp/kick.wav"): np.zeros((2, 16), dtype=np.float32)}
        sfz._sample_sr_cache = {Path("/tmp/kick.wav"): 48000}
        sfz._pitched_cache = {
            (Path("/tmp/kick.wav"), 0.0): np.zeros((2, 16), dtype=np.float32)
        }

        cloned = sfz.clone()
        assert cloned is not sfz
        assert cloned.sfz_path == sfz.sfz_path
        assert cloned.gain == pytest.approx(0.75)
        assert len(cloned.regions) == 1
        assert cloned.regions is not sfz.regions
        assert cloned.regions[0] is not sfz.regions[0]
        assert cloned._sample_cache == {}
        assert cloned._sample_sr_cache == {}
        assert cloned._pitched_cache == {}

        cloned.regions[0].lokey = 40
        assert sfz.regions[0].lokey == 36


class TestSessionTrackBusPlaylistCloneAndIsolation:
    def test_track_bus_playlist_clone(self) -> None:
        t = Track(name="lead", fx=FXChain().lowpass(1500.0), pan=-0.25)
        t_clone = t.clone()
        assert t_clone is not t
        assert t_clone.fx is not t.fx
        t_clone.pan = 0.5
        assert t.pan == pytest.approx(-0.25)

        b = Bus(name="drums", fx=FXChain().gain(-2.0), fader_db=-1.5)
        b_clone = b.clone()
        assert b_clone is not b
        assert b_clone.fx is not b.fx
        b_clone.fader_db = 2.0
        assert b.fader_db == pytest.approx(-1.5)

        pl = Playlist()
        pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
        pl.add_clip("lead", PatternClip(pattern=pat, start_beat=0.0))
        pl_clone = pl.clone()
        assert pl_clone is not pl
        cloned_clip = pl_clone.clips_for("lead")[0]
        assert isinstance(cloned_clip, PatternClip)
        assert cloned_clip.pattern is not pat

    def test_session_clone_rebinds_playlist_and_preserves_intra_session_pattern_identity(
        self,
    ) -> None:
        s = Session(bpm=120.0, bars=2.0)
        s.add_bus("music", fx=FXChain().lowpass(4000.0))
        s.add_aux("verb", fx=FXChain().reverb(mix=1.0))
        pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])

        s.add_track(
            "lead",
            audio=_sine(440.0, 0.25),
            bus="music",
            fx=FXChain().gain(-2.0),
            sends={"verb": -6.0},
        )
        s.add_track("synth", instrument=vibewhl.Synth(), bus="music")
        s.place_pattern(pat, 0.0, tracks=["synth"])
        s.place_pattern(pat, 4.0, tracks=["synth"])
        s.add_modulation("lead.fx:0.gain_db", LFO(rate_hz=1.0), depth=2.0)
        s.add_sidechain(target="music", trigger="lead")

        cloned = s.clone()
        assert cloned is not s
        assert cloned.playlist is not s.playlist
        assert cloned.tracks["lead"]._playlist is cloned.playlist
        assert cloned.tracks["synth"]._playlist is cloned.playlist
        assert cloned.tracks["lead"]._playlist is not s.playlist

        # Intra-session Pattern identity is preserved across clips via memo,
        # while isolated from the original Session's Pattern.
        cloned_clips = cloned.playlist.clips_for("synth")
        assert len(cloned_clips) == 2
        assert isinstance(cloned_clips[0], PatternClip)
        assert isinstance(cloned_clips[1], PatternClip)
        assert cloned_clips[0].pattern is cloned_clips[1].pattern
        assert cloned_clips[0].pattern is not pat

        # Mutations to cloned Session do not leak back into original Session.
        cloned.tracks["lead"].fx.set_stage_param(0, "gain_db", 5.0)  # type: ignore[union-attr]
        cloned.buses["music"].fader_db = -9.0
        cloned_clips[0].pattern.notes.append(
            NoteEvent(pitch=67, start_beat=1.0, duration_beats=1.0)
        )
        assert s.tracks["lead"].fx.stages[0].params["gain_db"] == pytest.approx(-2.0)  # type: ignore[union-attr]
        assert s.buses["music"].fader_db == pytest.approx(0.0)
        assert len(pat.notes) == 1

    def test_attachment_isolation_default_and_opt_out_and_shared_pattern(self) -> None:
        s = Session(bpm=120.0, bars=2.0)
        shared_fx = FXChain().lowpass(2000.0)
        shared_midi = MidiFXChain().arpeggiator(mode="up")
        shared_auto = AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, -3.0)]
        )
        shared_clip = AudioClip(
            source=_sine(440.0, 0.2), start_beat=0.0, fx=FXChain().gain(-1.0)
        )

        # isolate=True (default) clones caller-supplied fx, midi_fx, automation, and clips.
        t_iso = s.add_track(
            "t_iso",
            clips=[shared_clip],
            fx=shared_fx,
            midi_fx=shared_midi,
            volume_automation=shared_auto,
        )
        assert t_iso.fx is not shared_fx
        assert t_iso.midi_fx is not shared_midi
        assert t_iso.volume_automation is not shared_auto
        assert t_iso.clips[0] is not shared_clip

        shared_fx.set_stage_param(0, "cutoff_hz", 300.0)
        shared_midi.set_stage_param(0, "mode", "down")
        shared_auto.points.append(AutomationPoint(8.0, -6.0))
        shared_clip.gain_db = -12.0
        assert t_iso.fx.stages[0].params["cutoff_hz"] == pytest.approx(2000.0)  # type: ignore[union-attr]
        assert t_iso.midi_fx.stages[0].params["mode"] == "up"  # type: ignore[union-attr]
        assert len(t_iso.volume_automation.points) == 2  # type: ignore[union-attr]
        assert t_iso.clips[0].gain_db == pytest.approx(0.0)

        # add_bus / add_aux isolate=True by default, isolate=False aliases.
        bus_fx = FXChain().gain(-3.0)
        b_iso = s.add_bus("b_iso", fx=bus_fx)
        assert b_iso.fx is not bus_fx
        b_alias = s.add_bus("b_alias", fx=bus_fx, isolate=False)
        assert b_alias.fx is bus_fx
        aux_fx = FXChain().reverb(mix=1.0)
        a_iso = s.add_aux("a_iso", fx=aux_fx)
        assert a_iso.fx is not aux_fx
        a_alias = s.add_aux("a_alias", fx=aux_fx, isolate=False)
        assert a_alias.fx is aux_fx

        # add_clip isolate=True clones clip, isolate=False aliases clip.
        c2 = AudioClip(source=_sine(220.0, 0.2), start_beat=1.0)
        attached_c2 = s.add_clip("t_iso", c2)
        assert attached_c2 is not c2
        c3 = AudioClip(source=_sine(330.0, 0.2), start_beat=2.0)
        attached_c3 = s.add_clip("t_iso", c3, isolate=False)
        assert attached_c3 is c3

        # FL-style shared Pattern semantics are preserved on add_track / add_clip / place_pattern.
        pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
        pclip = PatternClip(
            pattern=pat, start_beat=0.0, midi_fx=MidiFXChain().arpeggiator(mode="up")
        )
        t_pat = s.add_track("t_pat", instrument=vibewhl.Synth(), clips=[pclip])
        attached_pclip = t_pat.clips[0]
        assert isinstance(attached_pclip, PatternClip)
        assert attached_pclip is not pclip
        assert attached_pclip.midi_fx is not pclip.midi_fx
        assert attached_pclip.pattern is pat  # FL-style shared Pattern!

        placed = s.place_pattern(pat, 4.0, tracks=["t_pat"])
        assert placed[0].pattern is pat


# =============================================================================
# Solution #14: Typed error hierarchy, eager mix guards, and CLI error mapping
# =============================================================================


class TestTypedErrorHierarchyAndValidationReport:
    def test_top_level_exports_and_backward_compatible_inheritance(self) -> None:
        assert issubclass(SessionValidationError, (VibewhlError, ValueError))
        assert issubclass(
            MissingDependencyError,
            (SessionValidationError, VibewhlError, RuntimeError, ValueError),
        )
        assert issubclass(ParameterValidationError, (VibewhlError, ValueError))
        assert issubclass(OfflineAssetError, (VibewhlError, RuntimeError))
        assert issubclass(MacroRouteDisabledError, (VibewhlError, KeyError))

        for name in (
            "VibewhlError",
            "SessionValidationError",
            "MissingDependencyError",
            "ParameterValidationError",
        ):
            assert name in vibewhl.__all__
            assert hasattr(vibewhl, name)
            assert hasattr(vibewhl.core, name)

    def test_error_to_dict_is_json_serializable_including_nan(self) -> None:
        err = ParameterValidationError(
            "Track.fader_db must be finite",
            parameter="Track.fader_db",
            value=float("nan"),
            valid_range="finite number",
            hint="Use a finite dB value.",
            location="track:lead.fader_db",
        )
        payload = err.to_dict()
        dumped = json.dumps(payload)
        parsed = json.loads(dumped)
        assert parsed["type"] == "ParameterValidationError"
        assert parsed["code"] == "invalid_parameter"
        assert parsed["parameter"] == "Track.fader_db"
        assert parsed["value"] == "nan"
        assert parsed["valid_range"] == "finite number"
        assert parsed["location"] == "track:lead.fader_db"

    def test_validation_report_raise_for_errors_typed_classes(self) -> None:
        rep = ValidationReport()
        rep.add_error(
            code="unknown_bus",
            location="track:lead.bus",
            message="Unknown bus 'missing'",
            hint="Call session.add_bus('missing') first.",
        )
        with pytest.raises(SessionValidationError) as exc_info:
            rep.raise_for_errors()
        exc = exc_info.value
        assert isinstance(exc, ValueError)
        assert exc.report is rep
        assert len(exc.errors) == 1
        assert len(exc.issues) == 1
        assert exc.code == "unknown_bus"
        assert exc.hint == "Call session.add_bus('missing') first."
        assert exc.to_dict()["issues"][0]["code"] == "unknown_bus"

        dep_rep = ValidationReport()
        dep_rep.add_error(
            code="missing_ffmpeg",
            location="export",
            message="ffmpeg binary not found",
            hint="Install ffmpeg to export M4A.",
        )
        with pytest.raises(MissingDependencyError) as dep_info:
            dep_rep.raise_for_errors()
        dep_exc = dep_info.value
        assert isinstance(dep_exc, SessionValidationError)
        assert isinstance(dep_exc, RuntimeError)
        assert dep_exc.code == "missing_ffmpeg"


class TestEagerMixGuardsAndDefensiveValidation:
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_eager_non_finite_guards_on_models(self, bad: float) -> None:
        with pytest.raises(ParameterValidationError):
            SendRoute(target="verb", gain_db=bad)
        with pytest.raises(ParameterValidationError):
            Track(name="lead", fader_db=bad)
        with pytest.raises(ParameterValidationError):
            Track(name="lead", trim_db=bad)
        with pytest.raises(ParameterValidationError):
            Track(name="lead", pan=bad)
        with pytest.raises(ParameterValidationError):
            Track(name="lead", width=bad)
        with pytest.raises(ParameterValidationError):
            VCAGroup(name="drums", fader_db=bad)
        with pytest.raises(ParameterValidationError):
            Bus(name="music", fader_db=bad)
        with pytest.raises(ParameterValidationError):
            Bus(name="music", trim_db=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", threshold_db=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", ratio=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", attack_ms=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", release_ms=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", max_depth_db=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", freq_hz=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", q=bad)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", max_cut_db=bad)

    def test_eager_bounds_guards_and_deprecated_gain_db_setters(self) -> None:
        with pytest.raises(ParameterValidationError):
            Track(name="lead", pan=1.5)
        with pytest.raises(ParameterValidationError):
            Track(name="lead", width=-0.1)
        with pytest.raises(ParameterValidationError):
            Bus(name="music", pan=-1.2)
        with pytest.raises(ParameterValidationError):
            Bus(name="music", width=-0.5)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", ratio=0.0)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", attack_ms=-1.0)
        with pytest.raises(ParameterValidationError):
            SidechainRoute(target="pad", trigger="kick", max_depth_db=-2.0)

        t = Track(name="lead")
        b = Bus(name="music")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(ParameterValidationError):
                t.gain_db = float("nan")
            with pytest.raises(ParameterValidationError):
                b.gain_db = float("inf")

    def test_automation_point_and_midi_fx_set_param_validation(self) -> None:
        with pytest.raises(ParameterValidationError):
            AutomationPoint(beat=float("nan"), value=0.0)
        with pytest.raises(ParameterValidationError):
            AutomationPoint(beat=0.0, value=float("inf"))
        with pytest.raises(ParameterValidationError):
            AutomationPoint(beat=0.0, value=0.5, tension=float("nan"))

        stage = MidiFXChain().arpeggiator(mode="up", rate_beats=0.25).stages[0]
        with pytest.raises(ParameterValidationError):
            stage.set_param("mode", "invalid_mode")
        # Params must remain unchanged after rejected mutation.
        assert stage.params["mode"] == "up"

    def test_post_construction_nan_mutation_caught_by_validate_and_mix_graph(
        self,
    ) -> None:
        s = Session(bpm=120.0, bars=1.0)
        t = s.add_track("lead", audio=_sine(440.0, 0.25))
        t.fader_db = float("nan")

        rep = s.validate()
        assert not rep.ok
        assert any(
            e.code == "invalid_mix_parameter" and "track:lead.fader_db" in e.location
            for e in rep.errors
        )

        # Even if validate() is bypassed, _render_mix_graph fails instead of
        # silently rendering NaN as unity gain.
        with pytest.raises(ParameterValidationError):
            s._render_mix_graph(s.timeline, s.total_samples, bus_order=[])

        # Also check static pan/width NaN in _render_mix_graph.
        t.fader_db = 0.0
        t.pan = float("nan")
        with pytest.raises(ParameterValidationError):
            s._render_mix_graph(s.timeline, s.total_samples, bus_order=[])


class TestCLIErrorMappingPreservesTypedMetadata:
    def test_map_exception_to_cli_error_preserves_code_hint_and_issues(self) -> None:
        rep = ValidationReport()
        rep.add_error(
            code="unknown_bus",
            location="track:lead.bus",
            message="Track 'lead' routes to unknown bus 'missing'.",
            hint="Call session.add_bus('missing') first.",
        )
        try:
            rep.raise_for_errors()
        except SessionValidationError as exc:
            cli_err, exit_code = _map_exception_to_cli_error(exc)

        assert exit_code != 0
        assert cli_err.error_code == "UNKNOWN_BUS"
        assert cli_err.hint == "Call session.add_bus('missing') first."
        assert cli_err.issues is not None
        assert len(cli_err.issues) == 1
        assert cli_err.issues[0]["code"] == "unknown_bus"
        data = json.loads(cli_err.to_json())
        assert data["error_code"] == "UNKNOWN_BUS"
        assert data["issues"][0]["location"] == "track:lead.bus"

        param_err = ParameterValidationError(
            "Track.pan must be <= 1.0",
            parameter="Track.pan",
            value=2.0,
            valid_range="[-1.0, 1.0]",
            hint="Use a pan value in [-1.0, 1.0].",
        )
        cli_param, _ = _map_exception_to_cli_error(param_err)
        assert cli_param.error_code == "INVALID_PARAMETER"
        assert cli_param.hint == "Use a pan value in [-1.0, 1.0]."
        assert cli_param.issues is None
        assert "issues" not in json.loads(cli_param.to_json())

        off_err = OfflineAssetError("Asset missing in offline mode")
        cli_off, _ = _map_exception_to_cli_error(off_err)
        assert cli_off.error_code == "OFFLINE_ASSET_MISSING"
        assert cli_off.category == "runtime_error"

        # Ensure math module is exercised cleanly
        assert math.isfinite(0.0)
