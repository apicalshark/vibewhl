"""Tests for track freeze, bounce-in-place, VCA groups, and independent send pan."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    FXChain,
    NoteEvent,
    Pattern,
    SendRoute,
    Session,
)
from vibewhl.assembly.dawproject import export_dawproject
from vibewhl.assembly.session import VCAGroup
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.timeline import Timeline


class _CountingSineInstrument:
    """Deterministic sine-wave test instrument that counts render() calls."""

    def __init__(self, *, gain: float = 0.5, tail_seconds: float = 0.0) -> None:
        self.gain = float(gain)
        self.tail_seconds = float(tail_seconds)
        self.render_calls = 0

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline,
        duration_beats: float,
    ) -> AudioBuffer:
        self.render_calls += 1
        total_samples = timeline.beats_to_samples(duration_beats)
        out = np.zeros((2, total_samples), dtype=np.float32)
        for note in notes:
            start = timeline.beats_to_samples(note.start_beat)
            end = timeline.beats_to_samples(note.start_beat + note.duration_beats)
            tail_n = round(self.tail_seconds * SAMPLE_RATE)
            full_end = min(total_samples, end + tail_n)
            if start >= total_samples or full_end <= start:
                continue
            freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
            n = full_end - start
            t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
            env = np.ones(n, dtype=np.float64)
            note_len = max(0, min(end, total_samples) - start)
            if full_end > end and tail_n > 0:
                tail_slice = full_end - end
                env[note_len:] = np.linspace(1.0, 0.0, tail_slice, endpoint=False)
            amp = self.gain * (note.velocity / 127.0)
            wave = (amp * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            out[0, start:full_end] += wave
            out[1, start:full_end] += wave
        return AudioBuffer(out)


def _tone_buf(
    seconds: float = 1.0, freq: float = 220.0, amp: float = 0.5
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _rms_db(arr: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms <= 1e-12:
        return -120.0
    return 20.0 * float(np.log10(rms))


# ---------------------------------------------------------------------------
# 1. Track Freeze & Unfreeze
# ---------------------------------------------------------------------------


def test_freeze_track_reuses_cache_across_renders_and_preview(tmp_path: Path) -> None:
    inst = _CountingSineInstrument(gain=0.4)
    session = Session(bpm=120.0, bars=2.0, title="FreezeTest")
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100),
            NoteEvent(pitch=64, start_beat=4.0, duration_beats=2.0, velocity=100),
        ]
    )
    track = session.add_track("lead_synth", instrument=inst, pattern=pat)

    assert not track.is_frozen
    assert track.freeze_hash is None

    session.freeze_track("lead_synth", include_fx=True)
    assert inst.render_calls == 1
    assert track.is_frozen
    assert track.freeze_include_fx is True
    assert isinstance(track.freeze_hash, str) and len(track.freeze_hash) == 64

    # Two full renders + one windowed preview must invoke instrument.render() ZERO times.
    b1 = session.render(tmp_path / "r1", bypass_mastering=True)
    b2 = session.render(tmp_path / "r2", bypass_mastering=True)
    prev = session.render_preview(beats=(0.0, 4.0), preroll_beats=0.0)

    assert inst.render_calls == 1
    np.testing.assert_array_equal(b1.mix.data, b2.mix.data)
    assert prev.audio.num_samples == session.timeline.beats_to_samples(4.0)
    np.testing.assert_allclose(
        prev.audio.data,
        b1.mix.data[:, : prev.audio.num_samples],
        atol=1e-6,
    )

    # Inspect exposes freeze metadata
    info = session.inspect()
    assert info["tracks"]["lead_synth"]["is_frozen"] is True
    assert info["tracks"]["lead_synth"]["freeze_include_fx"] is True
    assert info["tracks"]["lead_synth"]["freeze_hash"] == track.freeze_hash
    assert "[F:pre]" in session.inspect_text()


def test_freeze_track_hash_invalidation_on_clip_bpm_and_instrument_change(
    tmp_path: Path,
) -> None:
    inst = _CountingSineInstrument(gain=0.3)
    session = Session(bpm=120.0, bars=1.0)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)]
    )
    track = session.add_track("lead", instrument=inst, pattern=pat)

    # 1) Instrument parameter change invalidates freeze
    session.freeze_track("lead", include_fx=True)
    h1 = track.freeze_hash
    assert inst.render_calls == 1

    inst.gain = 0.6
    assert session._compute_track_freeze_hash(track, include_fx=True) != h1
    b_new = session.render(tmp_path / "after_gain", bypass_mastering=True)
    assert inst.render_calls == 2
    assert not track.is_frozen  # stale freeze invalidated

    # 2) BPM change invalidates freeze
    session.freeze_track("lead", include_fx=True)
    h2 = track.freeze_hash
    assert inst.render_calls == 3
    session.bpm = 140.0
    assert session._compute_track_freeze_hash(track, include_fx=True) != h2
    with pytest.warns(UserWarning, match=r"out of sync.*refreshing frozen buffer"):
        session.render(tmp_path / "after_bpm", bypass_mastering=True)
    assert inst.render_calls == 4

    # 3) Clip change invalidates freeze
    session.freeze_track("lead", include_fx=True)
    h3 = track.freeze_hash
    assert inst.render_calls == 5
    pat.notes.append(
        NoteEvent(pitch=67, start_beat=2.0, duration_beats=1.0, velocity=110)
    )
    assert session._compute_track_freeze_hash(track, include_fx=True) != h3
    b_clip = session.render(tmp_path / "after_clip", bypass_mastering=True)
    assert inst.render_calls == 6
    assert np.max(np.abs(b_clip.mix.data)) > 0.0
    assert np.max(np.abs(b_new.mix.data)) > 0.0


def test_unfreeze_track_lossless_matches_unfrozen_control(tmp_path: Path) -> None:
    pat = Pattern(
        notes=[NoteEvent(pitch=62, start_beat=0.0, duration_beats=3.0, velocity=105)]
    )
    fx_a = FXChain().gain(3.0)
    fx_b = FXChain().gain(3.0)

    s_frozen = Session(bpm=120.0, bars=1.0)
    inst_a = _CountingSineInstrument(gain=0.35)
    t_a = s_frozen.add_track(
        "synth", instrument=inst_a, pattern=pat, fx=fx_a, trim_db=-2.0
    )
    attached_fx = t_a.fx

    s_ctrl = Session(bpm=120.0, bars=1.0)
    inst_b = _CountingSineInstrument(gain=0.35)
    s_ctrl.add_track("synth", instrument=inst_b, pattern=pat, fx=fx_b, trim_db=-2.0)

    s_frozen.freeze_track("synth", include_fx=True)
    assert t_a.instrument is inst_a
    assert t_a.fx is attached_fx
    assert len(t_a.clips) == 1

    s_frozen.unfreeze_track("synth")
    assert not t_a.is_frozen
    assert t_a.freeze_hash is None
    assert t_a.instrument is inst_a
    assert t_a.fx is attached_fx

    r_unfrozen = s_frozen.render(tmp_path / "unfrozen", bypass_mastering=True)
    r_ctrl = s_ctrl.render(tmp_path / "ctrl", bypass_mastering=True)
    np.testing.assert_allclose(r_unfrozen.mix.data, r_ctrl.mix.data, atol=1e-6)


def test_freeze_track_cache_dir_and_path_traversal_safety(tmp_path: Path) -> None:
    cache_dir = tmp_path / "freeze_cache"
    inst = _CountingSineInstrument(gain=0.4)
    session = Session(bpm=120.0, bars=1.0)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    )
    evil_name = "../../escape_attempt"
    track = session.add_track(evil_name, instrument=inst, pattern=pat)

    buf1 = session.freeze_track(
        evil_name, include_fx=True, cache_dir=cache_dir
    ).frozen_audio
    assert buf1 is not None
    assert track.freeze_cache_path is not None
    assert track.freeze_cache_path.is_file()
    assert track.freeze_cache_path.resolve().is_relative_to(cache_dir.resolve())
    assert inst.render_calls == 1

    # A second session with the same content hash loads from disk without re-synthesizing.
    inst2 = _CountingSineInstrument(gain=0.4)
    session2 = Session(bpm=120.0, bars=1.0)
    session2.add_track(evil_name, instrument=inst2, pattern=pat)
    buf2 = session2.freeze_track(
        evil_name, include_fx=True, cache_dir=cache_dir
    ).frozen_audio
    assert buf2 is not None
    assert inst2.render_calls == 0
    np.testing.assert_allclose(buf2.data, buf1.data, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Bounce-in-Place
# ---------------------------------------------------------------------------


def test_bounce_in_place_matches_original_and_includes_tail(tmp_path: Path) -> None:
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=3.0, duration_beats=1.0, velocity=100)]
    )
    # Reference session with 1.5 bars (6 beats) so the 2-beat tail is fully captured.
    s_ref = Session(bpm=120.0, bars=1.5)
    s_ref.add_track(
        "lead",
        instrument=_CountingSineInstrument(gain=0.5, tail_seconds=0.8),
        pattern=pat,
        fx=FXChain().gain(-3.0),
    )
    ref_bundle = s_ref.render(tmp_path / "ref", bypass_mastering=True)

    # Source session with 1.0 bar (4 beats) bounced with tail_beats=2.0 -> 6 beats total.
    s = Session(bpm=120.0, bars=1.0)
    s.add_track(
        "lead",
        instrument=_CountingSineInstrument(gain=0.5, tail_seconds=0.8),
        pattern=pat,
        fx=FXChain().gain(-3.0),
    )
    clip = s.bounce_in_place(
        "lead",
        include_fx=True,
        tail_beats=2.0,
        target_track="lead_audio",
        keep_source=False,
    )

    assert isinstance(clip, AudioClip)
    assert isinstance(clip.source, AudioBuffer)
    assert "lead_audio" in s.tracks
    assert s.tracks["lead"].mute is True
    assert clip in s.tracks["lead_audio"].clips
    assert clip.source.num_samples == s.timeline.beats_to_samples(6.0)
    np.testing.assert_allclose(clip.source.data, ref_bundle.mix.data, atol=1e-6)

    # Rendering the bounced session (extended to 1.5 bars) matches reference exactly.
    s.bars = 1.5
    bounced_bundle = s.render(tmp_path / "bounced", bypass_mastering=True)
    np.testing.assert_allclose(bounced_bundle.mix.data, ref_bundle.mix.data, atol=1e-6)


def test_bounce_in_place_replace_and_keep_source_modes(tmp_path: Path) -> None:
    pat = Pattern(
        notes=[NoteEvent(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=100)]
    )

    # keep_source=True with target_track=None creates <name>_bounced
    s1 = Session(bpm=120.0, bars=1.0)
    s1.add_track("pad", instrument=_CountingSineInstrument(gain=0.4), pattern=pat)
    clip1 = s1.bounce_in_place("pad", include_fx=False, keep_source=True)
    assert "pad_bounced" in s1.tracks
    assert not s1.tracks["pad"].mute
    assert clip1 in s1.tracks["pad_bounced"].clips

    # keep_source=False with target_track=None replaces track in-place
    s2 = Session(bpm=120.0, bars=1.0)
    s2.add_track("pad", instrument=_CountingSineInstrument(gain=0.4), pattern=pat)
    clip2 = s2.bounce_in_place("pad", include_fx=False, keep_source=False)
    assert s2.tracks["pad"].instrument is None
    assert s2.tracks["pad"].clips == [clip2]
    res = s2.render(tmp_path / "inplace", bypass_mastering=True)
    assert np.max(np.abs(res.mix.data)) > 0.1


# ---------------------------------------------------------------------------
# 3. VCA Groups
# ---------------------------------------------------------------------------


def test_vca_group_static_and_automated_preserves_wet_dry_ratio(tmp_path: Path) -> None:
    def _build_session(vca_db: float, *, use_automation: bool = False) -> Session:
        s = Session(bpm=120.0, bars=1.0)
        s.add_aux("post_reverb")
        s.add_aux("pre_delay")
        s.add_track(
            "kick",
            _tone_buf(2.0, freq=110.0, amp=0.5),
            sends=[
                SendRoute(target="post_reverb", gain_db=-6.0, pre_fader=False),
                SendRoute(target="pre_delay", gain_db=-6.0, pre_fader=True),
            ],
        )
        s.add_track(
            "snare",
            _tone_buf(2.0, freq=220.0, amp=0.4),
            sends=[
                SendRoute(target="post_reverb", gain_db=-6.0, pre_fader=False),
                SendRoute(target="pre_delay", gain_db=-6.0, pre_fader=True),
            ],
        )
        if use_automation:
            lane = AutomationLane(
                points=[
                    AutomationPoint(beat=0.0, value=vca_db),
                    AutomationPoint(beat=4.0, value=vca_db),
                ]
            )
            s.add_vca_group(
                "drums_vca", members=["kick"], fader_db=0.0, volume_automation=lane
            )
            s.assign_vca("drums_vca", "snare")
        else:
            s.add_vca_group("drums_vca", members=["kick", "snare"], fader_db=vca_db)
        return s

    base = _build_session(0.0).render(
        tmp_path / "base",
        bypass_mastering=True,
        save_bus_stems=True,
        mix_subtype="FLOAT",
    )
    static_down = _build_session(-12.0).render(
        tmp_path / "static_down",
        bypass_mastering=True,
        save_bus_stems=True,
        mix_subtype="FLOAT",
    )
    auto_down = _build_session(-12.0, use_automation=True).render(
        tmp_path / "auto_down",
        bypass_mastering=True,
        save_bus_stems=True,
        mix_subtype="FLOAT",
    )

    for label, pulled in (("static", static_down), ("automated", auto_down)):
        kick_delta = _rms_db(pulled.stems["kick"].data) - _rms_db(
            base.stems["kick"].data
        )
        snare_delta = _rms_db(pulled.stems["snare"].data) - _rms_db(
            base.stems["snare"].data
        )
        post_delta = _rms_db(pulled.bus_stems["post_reverb"].data) - _rms_db(
            base.bus_stems["post_reverb"].data
        )
        pre_delta = _rms_db(pulled.bus_stems["pre_delay"].data) - _rms_db(
            base.bus_stems["pre_delay"].data
        )

        assert kick_delta == pytest.approx(-12.0, abs=0.05), label
        assert snare_delta == pytest.approx(-12.0, abs=0.05), label
        assert post_delta == pytest.approx(-12.0, abs=0.05), label
        # Wet-dry ratio shift = post_delta - kick_delta == 0.00 dB
        assert (post_delta - kick_delta) == pytest.approx(0.0, abs=0.01), label
        # Pre-fader send is completely unaffected by VCA fader
        assert pre_delta == pytest.approx(0.0, abs=0.01), label


def test_vca_modulation_mute_solo_and_preview(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("kick", _tone_buf(2.0, freq=100.0, amp=0.5))
    s.add_track("bass", _tone_buf(2.0, freq=55.0, amp=0.5))
    vca = s.add_vca_group("drums_vca", members=["kick"], fader_db=0.0)
    assert isinstance(vca, VCAGroup)

    # Target resolution & modulation via vca:<name>.fader_db
    assert s._resolve_target("vca:drums_vca.fader_db") == (
        "vca",
        "drums_vca",
        "fader_db",
        None,
    )
    assert any(t["target"] == "vca:drums_vca.fader_db" for t in s.list_targets())
    s.add_modulation(
        "vca:drums_vca.fader_db",
        AutomationLane(
            points=[
                AutomationPoint(beat=0.0, value=-12.0),
                AutomationPoint(beat=4.0, value=-12.0),
            ]
        ),
        mode="replace",
    )
    mod_res = s.render(tmp_path / "vca_mod", bypass_mastering=True)
    prev_res = s.render_preview(beats=(0.0, 2.0), preroll_beats=0.0)
    assert _rms_db(mod_res.stems["kick"].data) == pytest.approx(
        _rms_db(_tone_buf(2.0, freq=100.0, amp=0.5).data) - 12.0, abs=0.05
    )
    np.testing.assert_allclose(
        prev_res.audio.data,
        mod_res.mix.data[:, : prev_res.audio.num_samples],
        atol=1e-5,
    )

    # VCA solo propagates to member tracks
    s.modulations.clear()
    vca.fader_db = 0.0
    vca.solo = True
    solo_res = s.render(tmp_path / "vca_solo", bypass_mastering=True)
    assert "kick" in solo_res.stems
    assert "bass" not in solo_res.stems

    # VCA mute propagates to member tracks
    vca.solo = False
    vca.mute = True
    mute_res = s.render(tmp_path / "vca_mute", bypass_mastering=True)
    assert "kick" not in mute_res.stems
    assert "bass" in mute_res.stems

    # Inspect includes vca_groups
    info = s.inspect()
    assert "drums_vca" in info["vca_groups"]
    assert info["vca_groups"]["drums_vca"]["members"] == ["kick"]
    assert "VCA Groups" in s.inspect_text()


# ---------------------------------------------------------------------------
# 4. Independent Send Pan & DAWproject Reporting
# ---------------------------------------------------------------------------


def test_independent_send_pan_opposite_side_and_inspect(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0)
    s.add_aux("reverb_aux")
    s.add_track(
        "guitar",
        _tone_buf(2.0, freq=330.0, amp=0.5),
        pan=-1.0,
        sends=[SendRoute(target="reverb_aux", gain_db=0.0, pan=1.0)],
    )

    bundle = s.render(tmp_path / "send_pan", bypass_mastering=True, save_bus_stems=True)
    dry = bundle.stems["guitar"].data
    wet = bundle.bus_stems["reverb_aux"].data

    # Dry track is hard left: L audible, R silent
    assert _rms_db(dry[0]) > -10.0
    assert _rms_db(dry[1]) < -100.0

    # Reverb aux receives full signal on right channel, silent on left channel
    assert _rms_db(wet[0]) < -100.0
    assert _rms_db(wet[1]) == pytest.approx(_rms_db(dry[0]), abs=0.05)

    # Inspect exposes send pan
    info = s.inspect()
    sends_info = info["tracks"]["guitar"]["sends"]
    assert sends_info[0]["pan"] == pytest.approx(1.0)


def test_send_pan_none_preserves_existing_behavior_and_send_pan_modulation(
    tmp_path: Path,
) -> None:
    # pan=None on post-fader follows dry pan; pre-fader stays unpanned
    s = Session(bpm=120.0, bars=1.0)
    s.add_aux("post_aux")
    s.add_aux("pre_aux")
    s.add_track(
        "gtr",
        _tone_buf(2.0, freq=330.0, amp=0.5),
        pan=-1.0,
        sends=[
            SendRoute(target="post_aux", gain_db=0.0, pre_fader=False, pan=None),
            SendRoute(target="pre_aux", gain_db=0.0, pre_fader=True, pan=None),
        ],
    )
    res = s.render(
        tmp_path / "pan_none",
        bypass_mastering=True,
        save_bus_stems=True,
        mix_subtype="FLOAT",
    )
    assert _rms_db(res.bus_stems["post_aux"].data[0]) > -10.0
    assert _rms_db(res.bus_stems["post_aux"].data[1]) < -100.0
    assert _rms_db(res.bus_stems["pre_aux"].data[0]) == pytest.approx(
        _rms_db(res.bus_stems["pre_aux"].data[1]), abs=0.01
    )

    # <owner>.send_pan:<target> modulation target
    assert s._resolve_target("gtr.send_pan:post_aux") == (
        "track",
        "gtr",
        "send_pan",
        "post_aux",
    )
    assert any(t["target"] == "gtr.send_pan:post_aux" for t in s.list_targets())
    s.add_modulation(
        "gtr.send_pan:post_aux",
        AutomationLane(
            points=[
                AutomationPoint(beat=0.0, value=1.0),
                AutomationPoint(beat=4.0, value=1.0),
            ]
        ),
        mode="replace",
    )
    mod_res = s.render(
        tmp_path / "pan_mod",
        bypass_mastering=True,
        save_bus_stems=True,
        mix_subtype="FLOAT",
    )
    assert _rms_db(mod_res.bus_stems["post_aux"].data[0]) < -100.0
    assert _rms_db(mod_res.bus_stems["post_aux"].data[1]) > -10.0


def test_dawproject_export_reports_send_pan(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0)
    s.add_aux("reverb_aux")
    s.add_track(
        "guitar",
        _tone_buf(1.0, freq=330.0, amp=0.4),
        pan=-1.0,
        sends=[SendRoute(target="reverb_aux", gain_db=-3.0, pan=1.0)],
    )
    out_file = tmp_path / "send_pan.dawproject"
    report = export_dawproject(s, out_file)
    assert out_file.is_file()
    assert any(
        "send_pan" in issue.item and issue.category == "routing"
        for issue in report.dropped
    )
    assert any("send:guitar->reverb_aux" in item for item in report.converted)


# ---------------------------------------------------------------------------
# 5. Bit-identical regression guard
# ---------------------------------------------------------------------------


def test_default_session_render_is_deterministic_without_new_features(
    tmp_path: Path,
) -> None:
    def _make() -> Session:
        s = Session(bpm=120.0, bars=1.0)
        s.add_aux("aux1")
        s.add_track(
            "t1",
            _tone_buf(2.0, freq=220.0, amp=0.4),
            pan=-0.3,
            fader_db=-2.0,
            sends={"aux1": -6.0},
        )
        return s

    r1 = _make().render(tmp_path / "d1", bypass_mastering=True, save_bus_stems=True)
    r2 = _make().render(tmp_path / "d2", bypass_mastering=True, save_bus_stems=True)
    np.testing.assert_array_equal(r1.mix.data, r2.mix.data)
    np.testing.assert_array_equal(r1.stems["t1"].data, r2.stems["t1"].data)
    np.testing.assert_array_equal(r1.bus_stems["aux1"].data, r2.bus_stems["aux1"].data)
