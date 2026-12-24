"""Regression tests for unified pre-FX gain / post-FX fader, strict signatures, and alias deprecations."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.session import Bus, SendRoute, Session, Track
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.modulation import LFO
from vibewhl.core.playlist import AudioClip, AutomationClip, ChordLane, Playlist
from vibewhl.fx.chain import FXChain


def _sine_buffer(
    freq: float = 220.0, seconds: float = 0.5, amp: float = 0.5
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def _rms(buf: AudioBuffer) -> float:
    return float(np.sqrt(np.mean(buf.data.astype(np.float64) ** 2)))


# ---------------------------------------------------------------------------
# 1 & 2. Unified Track / Bus pre-FX gain_db and post-FX fader_db
# ---------------------------------------------------------------------------


def test_track_and_bus_gain_and_fader_parity_through_nonlinear_fx(
    tmp_path: Path,
) -> None:
    """220 Hz sine through 24 dB distortion: Track and Bus match for both trim_db and fader_db."""
    sine = _sine_buffer(220.0, seconds=0.5, amp=0.5)

    # Track pre-FX trim_db=-12.0
    s_track_pre = Session(bpm=120.0, bars=0.25)
    s_track_pre.add_track(
        "t", sine, trim_db=-12.0, fx=FXChain().distortion(drive_db=24.0)
    )
    b_track_pre = s_track_pre.render(tmp_path / "track_pre", target_lufs=-14.0)

    # Bus pre-FX trim_db=-12.0
    s_bus_pre = Session(bpm=120.0, bars=0.25)
    s_bus_pre.add_bus("sub", trim_db=-12.0, fx=FXChain().distortion(drive_db=24.0))
    s_bus_pre.add_track("t", sine, bus="sub")
    b_bus_pre = s_bus_pre.render(tmp_path / "bus_pre", target_lufs=-14.0)

    rms_track_pre = _rms(b_track_pre.stems["t"])
    rms_bus_pre = _rms(b_bus_pre.bus_stems["sub"])
    assert rms_track_pre == pytest.approx(rms_bus_pre, rel=1e-4, abs=1e-5)

    # Track post-FX fader_db=-12.0
    s_track_post = Session(bpm=120.0, bars=0.25)
    s_track_post.add_track(
        "t", sine, fader_db=-12.0, fx=FXChain().distortion(drive_db=24.0)
    )
    b_track_post = s_track_post.render(tmp_path / "track_post", target_lufs=-14.0)

    # Bus post-FX fader_db=-12.0
    s_bus_post = Session(bpm=120.0, bars=0.25)
    s_bus_post.add_bus("sub", fader_db=-12.0, fx=FXChain().distortion(drive_db=24.0))
    s_bus_post.add_track("t", sine, bus="sub")
    b_bus_post = s_bus_post.render(tmp_path / "bus_post", target_lufs=-14.0)

    rms_track_post = _rms(b_track_post.stems["t"])
    rms_bus_post = _rms(b_bus_post.bus_stems["sub"])
    assert rms_track_post == pytest.approx(rms_bus_post, rel=1e-4, abs=1e-5)

    # Pre-FX trim vs post-FX fader must be materially different through 24 dB distortion.
    assert abs(rms_track_pre - rms_track_post) > 0.1


def test_bus_prefader_send_tap_is_post_fx_and_pre_fader(tmp_path: Path) -> None:
    """Bus pre-fader send tap runs after bus.fx and before Bus.fader_db."""
    sine = _sine_buffer(220.0, seconds=0.5, amp=0.5)
    sess = Session(bpm=120.0, bars=0.25)
    sess.add_aux("tap")
    sess.add_bus(
        "sub",
        fx=FXChain().distortion(drive_db=24.0),
        fader_db=-24.0,
        sends=[SendRoute(target="tap", gain_db=0.0, pre_fader=True)],
    )
    sess.add_track("t", sine, bus="sub")
    bundle = sess.render(tmp_path / "bus_prefader", target_lufs=-14.0)

    # Pre-fader tap should be ~24 dB hotter than the post-fader bus stem.
    tap_rms = _rms(bundle.bus_stems["tap"])
    sub_rms = _rms(bundle.bus_stems["sub"])
    expected_ratio = 10.0 ** (24.0 / 20.0)
    assert tap_rms / sub_rms == pytest.approx(expected_ratio, rel=1e-3)


def test_bus_and_aux_fader_db_exposed_in_inspect() -> None:
    """Bus.trim_db and Bus.fader_db are accepted by add_bus/add_aux and reported in inspect() and inspect_text()."""
    sess = Session(bpm=120.0, bars=1.0)
    b = sess.add_bus("drums", trim_db=-3.0, fader_db=-4.5)
    a = sess.add_aux("hall", trim_db=-1.0, fader_db=-6.0)
    assert b.trim_db == pytest.approx(-3.0)
    assert b.fader_db == pytest.approx(-4.5)
    assert a.trim_db == pytest.approx(-1.0)
    assert a.fader_db == pytest.approx(-6.0)

    info = sess.inspect()
    assert info["buses"]["drums"]["trim_db"] == pytest.approx(-3.0)
    assert info["buses"]["drums"]["fader_db"] == pytest.approx(-4.5)
    assert info["buses"]["hall"]["trim_db"] == pytest.approx(-1.0)
    assert info["buses"]["hall"]["fader_db"] == pytest.approx(-6.0)

    text = sess.inspect_text()
    assert "fader=-4.5dB" in text
    assert "fader=-6.0dB" in text


# ---------------------------------------------------------------------------
# 3. Target resolution & "volume" post-FX parity
# ---------------------------------------------------------------------------


def test_volume_targets_resolve_to_fader_db_on_tracks_and_buses() -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_bus("sub")
    sess.add_track("lead", _sine_buffer())

    for alias in ("volume", "volume_db", "level", "fader", "fader_db"):
        assert sess._resolve_target(f"lead.{alias}") == (
            "track",
            "lead",
            "fader_db",
            None,
        )
        assert sess._resolve_target(f"bus:sub.{alias}") == (
            "bus",
            "sub",
            "fader_db",
            None,
        )

    for alias in ("gain", "gain_db"):
        assert sess._resolve_target(f"lead.{alias}") == (
            "track",
            "lead",
            "gain_db",
            None,
        )
        assert sess._resolve_target(f"bus:sub.{alias}") == (
            "bus",
            "sub",
            "gain_db",
            None,
        )


def test_volume_modulation_matches_automation_clip_post_fx(tmp_path: Path) -> None:
    """Modulating 't.volume' and AutomationClip(target='volume') both attenuate post-FX identically."""
    sine = _sine_buffer(220.0, seconds=0.5, amp=0.5)
    lane = AutomationLane.from_pairs([(0.0, -12.0), (1.0, -12.0)])

    # Session 1: add_modulation("t.volume", lane)
    s_mod = Session(bpm=120.0, bars=0.25)
    s_mod.add_track("t", sine, fx=FXChain().distortion(drive_db=24.0))
    s_mod.add_modulation("t.volume", lane)
    b_mod = s_mod.render(tmp_path / "mod_vol", target_lufs=-14.0)

    # Session 2: AutomationClip(target="volume", lane=lane)
    s_clip = Session(bpm=120.0, bars=0.25)
    s_clip.add_track("t", sine, fx=FXChain().distortion(drive_db=24.0))
    s_clip.add_clip(
        "t",
        AutomationClip(lane=lane, target="volume", start_beat=0.0, length_beats=1.0),
    )
    b_clip = s_clip.render(tmp_path / "clip_vol", target_lufs=-14.0)

    # Session 3: Bus modulation on "bus:sub.volume"
    s_bus = Session(bpm=120.0, bars=0.25)
    s_bus.add_bus("sub", fx=FXChain().distortion(drive_db=24.0))
    s_bus.add_track("t", sine, bus="sub")
    s_bus.add_modulation("bus:sub.volume", lane)
    b_bus = s_bus.render(tmp_path / "bus_vol", target_lufs=-14.0)

    assert np.allclose(b_mod.stems["t"].data, b_clip.stems["t"].data, atol=1e-5)
    assert np.allclose(b_mod.stems["t"].data, b_bus.bus_stems["sub"].data, atol=1e-5)

    # Verify it differs from pre-FX gain_db modulation
    s_pre = Session(bpm=120.0, bars=0.25)
    s_pre.add_track("t", sine, fx=FXChain().distortion(drive_db=24.0))
    s_pre.add_modulation("t.gain_db", lane)
    b_pre = s_pre.render(tmp_path / "mod_gain", target_lufs=-14.0)
    assert abs(_rms(b_mod.stems["t"]) - _rms(b_pre.stems["t"])) > 0.1


# ---------------------------------------------------------------------------
# 4 & 5. Strict add_modulation and add_automation signatures
# ---------------------------------------------------------------------------


def test_add_modulation_strict_validation() -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_bus("sub")
    sess.add_track("bass", _sine_buffer())
    lfo_a = LFO("sine", rate_hz=1.0)
    lfo_b = LFO("tri", rate_hz=2.0)

    # Duplicate positional + keyword source must raise TypeError (no silent drop).
    with pytest.raises(TypeError, match="multiple values for 'source'"):
        sess.add_modulation("bass", "pan", lfo_a, source=lfo_b)

    with pytest.raises(TypeError, match="multiple values for 'source'"):
        sess.add_modulation("bass.pan", lfo_a, source=lfo_b)

    # Duplicate positional + keyword param must raise TypeError.
    with pytest.raises(TypeError, match="multiple values for 'param'"):
        sess.add_modulation("bass", "pan", param="width", source=lfo_a)

    # Non-str target (e.g. reversed order) must raise TypeError.
    with pytest.raises(TypeError, match="expected 'target' to be a str"):
        sess.add_modulation(lfo_a, "bass.pan")  # type: ignore[arg-type]

    # Three positional args with non-str second arg must raise TypeError.
    with pytest.raises(TypeError, match="parameter name"):
        sess.add_modulation("bass.pan", lfo_a, lfo_b)

    # String passed as source must raise TypeError.
    with pytest.raises(TypeError, match="expected a Modulator or AutomationLane"):
        sess.add_modulation("bass", "pan", "not_a_source")

    # Both track= and bus= must raise TypeError.
    with pytest.raises(TypeError, match="track.*bus"):
        sess.add_modulation(track="bass", bus="sub", param="pan", source=lfo_a)


def test_add_automation_enforces_automation_lane() -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("bass", _sine_buffer())
    lfo = LFO("sine", rate_hz=1.0)
    lane_a = AutomationLane.from_pairs([(0.0, -0.5), (1.0, 0.5)])
    lane_b = AutomationLane.from_pairs([(0.0, 0.0), (1.0, 0.0)])

    # Passing LFO raises TypeError with guidance to use add_modulation().
    with pytest.raises(TypeError, match="add_modulation"):
        sess.add_automation("bass.pan", lfo)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="add_modulation"):
        sess.add_automation("bass", "pan", lfo)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="add_modulation"):
        sess.add_automation("bass.pan", lane=lfo)  # type: ignore[arg-type]

    # Duplicate lane / source raises TypeError.
    with pytest.raises(TypeError, match="multiple values for 'lane'"):
        sess.add_automation("bass.pan", lane_a, lane=lane_b)

    with pytest.raises(TypeError, match="'lane=' and 'source='"):
        sess.add_automation("bass.pan", lane=lane_a, source=lane_b)

    # Valid AutomationLane forms succeed.
    r1 = sess.add_automation("bass.pan", lane_a)
    r2 = sess.add_automation("bass", "width", lane_a)
    r3 = sess.add_automation("bass.fader_db", lane=lane_a)
    assert r1.target == "bass.pan"
    assert r2.target == "bass.width"
    assert r3.target == "bass.fader_db"


# ---------------------------------------------------------------------------
# 6. Aligned Playlist.add_clip and Session.add_clip
# ---------------------------------------------------------------------------


def test_playlist_and_session_add_clip_alignment() -> None:
    clip = AudioClip(_sine_buffer(), start_beat=0.0)

    # Playlist canonical forms emit no warning.
    pl = Playlist()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pl.add_clip("lead", clip)
        pl.add_clip(clip, track="lead")
        pl.add_clip(track="lead", clip=clip)
    assert not any(issubclass(w.category, DeprecationWarning) for w in rec)
    assert len(pl.clips_for("lead")) == 3

    # Session canonical forms emit no warning.
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("lead", _sine_buffer())
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sess.add_clip("lead", clip)
        sess.add_clip(clip, track="lead")
        sess.add_clip(track="lead", clip=clip)
    assert not any(issubclass(w.category, DeprecationWarning) for w in rec)
    assert len(sess.playlist.clips_for("lead")) == 3

    # Reversed positional (clip, track_name) emits DeprecationWarning on both.
    with pytest.warns(DeprecationWarning, match="deprecated"):
        pl.add_clip(clip, "lead")
    with pytest.warns(DeprecationWarning, match="deprecated"):
        sess.add_clip(clip, "lead")

    # Conflicting or invalid inputs raise TypeError.
    with pytest.raises(TypeError, match="multiple values"):
        pl.add_clip("lead", clip, track="other")
    with pytest.raises(TypeError, match="multiple values"):
        pl.add_clip(clip, "lead", track="other")
    with pytest.raises(TypeError, match="multiple values"):
        sess.add_clip("lead", clip, track="other")
    with pytest.raises(TypeError):
        pl.add_clip(clip)
    with pytest.raises(TypeError):
        sess.add_clip("lead", "not_a_clip")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 7. Deprecation warnings for redundant aliases
# ---------------------------------------------------------------------------


def test_deprecated_aliases_emit_warning_and_delegate() -> None:
    # FXChain aliases
    chain = FXChain().gain(0.0)
    lfo = LFO("sine", rate_hz=1.0)

    with pytest.warns(DeprecationWarning, match="set_enabled"):
        chain.set_stage_enabled(0, False)
    assert chain.get_stage(0).enabled is False

    with pytest.warns(DeprecationWarning, match="set_mix"):
        chain.set_stage_mix(0, 0.5)
    assert chain.get_stage(0).mix == pytest.approx(0.5)

    with pytest.warns(DeprecationWarning, match="set_stage"):
        chain.configure_stage(0, enabled=True, mix=1.0)
    assert chain.get_stage(0).enabled is True
    assert chain.get_stage(0).mix == pytest.approx(1.0)

    with pytest.warns(DeprecationWarning, match="modulate_param"):
        chain.modulate(0, "gain_db", lfo)
    with pytest.warns(DeprecationWarning, match="modulate_param"):
        chain.add_param_modulation(0, "gain_db", lfo)
    with pytest.warns(DeprecationWarning, match="modulate_param"):
        chain.automate_param(0, "gain_db", lfo)
    assert len(chain._param_modulations) == 3

    # Canonical FXChain methods do not warn.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        chain.set_enabled(0, True)
        chain.set_mix(0, 0.8)
        chain.set_stage(0, enabled=True, mix=1.0)
        chain.modulate_param(0, "gain_db", lfo)
    assert not any(issubclass(w.category, DeprecationWarning) for w in rec)

    # Session.modulate alias
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("bass", _sine_buffer())
    with pytest.warns(DeprecationWarning, match="add_modulation"):
        route = sess.modulate("bass.pan", lfo, depth=0.3)
    assert route.target == "bass.pan"

    # Playlist.chordlane getter and setter
    pl = Playlist()
    with pytest.warns(DeprecationWarning, match="chord_lane"):
        cl = pl.chordlane
    assert cl is pl.chord_lane

    new_lane = ChordLane()
    with pytest.warns(DeprecationWarning, match="chord_lane"):
        pl.chordlane = new_lane
    assert pl.chord_lane is new_lane


def test_track_and_bus_deprecated_gain_db_warning_points_to_caller() -> None:
    """Track/Bus __post_init__ deprecation warnings point to caller code, not generated dataclass frames."""
    expected_file = Path(__file__).resolve()

    with warnings.catch_warnings(record=True) as rec_track:
        warnings.simplefilter("always")
        t = Track(name="lead", gain_db=-3.0)
    assert t.trim_db == pytest.approx(-3.0)
    dep_track = [w for w in rec_track if issubclass(w.category, DeprecationWarning)]
    assert len(dep_track) == 1
    assert Path(dep_track[0].filename).resolve() == expected_file

    with warnings.catch_warnings(record=True) as rec_bus:
        warnings.simplefilter("always")
        b = Bus(name="sub", gain_db=-4.0)
    assert b.fader_db == pytest.approx(-4.0)
    dep_bus = [w for w in rec_bus if issubclass(w.category, DeprecationWarning)]
    assert len(dep_bus) == 1
    assert Path(dep_bus[0].filename).resolve() == expected_file

    # Conflicting values still warn at caller frame and raise ValueError.
    with warnings.catch_warnings(record=True) as rec_conflict_t:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="trim_db.*gain_db"):
            Track(name="lead", trim_db=-1.0, gain_db=-3.0)
    assert len(rec_conflict_t) == 1
    assert Path(rec_conflict_t[0].filename).resolve() == expected_file

    with warnings.catch_warnings(record=True) as rec_conflict_b:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="fader_db.*gain_db"):
            Bus(name="sub", fader_db=-1.0, gain_db=-4.0)
    assert len(rec_conflict_b) == 1
    assert Path(rec_conflict_b[0].filename).resolve() == expected_file
