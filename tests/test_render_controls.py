"""Tests for Session.render() range slicing, draft mode, selective stems, validation, and progress callbacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    LFO,
    AudioBuffer,
    AudioClip,
    AutomationClip,
    AutomationLane,
    EnvelopeFollower,
    FXChain,
    ModulationRoute,
    NoteEvent,
    Pattern,
    PatternClip,
    RenderBundle,
    RenderOptions,
    RenderProgress,
    Session,
    ValidationReport,
    WavetableSynth,
)
from vibewhl.core.buffer import SAMPLE_RATE


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


class _SpySynth:
    """Instrument wrapper that records every render call and rendered notes."""

    def __init__(self) -> None:
        self.delegate = WavetableSynth("moog")
        self.call_count = 0
        self.rendered_notes: list[NoteEvent] = []

    def render(self, notes, **kwargs):
        self.call_count += 1
        self.rendered_notes = list(notes)
        return self.delegate.render(notes, **kwargs)


def test_render_section_and_bar_range_skips_outside_clips(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=6.0)
    session.playlist.add_section("intro", 0.0, 8.0)   # bars 0..2
    session.playlist.add_section("chorus", 8.0, 8.0)  # bars 2..4
    session.playlist.add_section("outro", 16.0, 8.0)  # bars 4..6

    spy = _SpySynth()
    p_intro = Pattern().add_note(48, 0.0, 1.0)
    p_chorus = Pattern().add_note(60, 0.0, 1.0).add_note(64, 4.0, 1.0)
    p_outro = Pattern().add_note(72, 0.0, 1.0)
    session.add_instrument_track(
        "lead",
        spy,
        clips=[
            PatternClip(p_intro, 0.0, 8.0),
            PatternClip(p_chorus, 8.0, 8.0),
            PatternClip(p_outro, 16.0, 8.0),
        ],
    )

    expected_samples = session.timeline.bars_to_samples(2.0)

    # Render named section "chorus"
    bundle = session.render(tmp_path / "chorus", section="chorus", draft=True)
    assert isinstance(bundle, RenderBundle)
    assert bundle.mix.num_samples == expected_samples
    assert spy.call_count == 1
    assert [(n.pitch, n.start_beat) for n in spy.rendered_notes] == [
        (60, 0.0),
        (64, 4.0),
    ]
    assert np.max(np.abs(bundle.mix.data)) > 0.01

    # Render equivalent bar range [2, 4)
    spy.call_count = 0
    spy.rendered_notes = []
    bundle_bars = session.render(tmp_path / "bars", start_bar=2, end_bar=4, draft=True)
    assert isinstance(bundle_bars, RenderBundle)
    assert bundle_bars.mix.num_samples == expected_samples
    assert spy.call_count == 1
    assert [(n.pitch, n.start_beat) for n in spy.rendered_notes] == [
        (60, 0.0),
        (64, 4.0),
    ]
    assert np.allclose(bundle.mix.data, bundle_bars.mix.data, atol=1e-6)

    # Conflicting section + bar bounds raises ValueError
    with pytest.raises(ValueError, match="Cannot specify both 'section'"):
        session.render(tmp_path / "bad1", section="chorus", start_bar=2)

    # Invalid bar ranges raise ValueError
    with pytest.raises(ValueError, match="start_bar must be >= 0"):
        session.render(tmp_path / "bad2", start_bar=-1, end_bar=2)
    with pytest.raises(ValueError, match="must be greater than start_bar"):
        session.render(tmp_path / "bad3", start_bar=4, end_bar=2)
    with pytest.raises(ValueError, match="exceeds session length"):
        session.render(tmp_path / "bad4", start_bar=0, end_bar=10)

    # Unknown section raises KeyError
    with pytest.raises(KeyError, match="Unknown section 'bridge'"):
        session.render(tmp_path / "bad5", section="bridge")


def test_render_range_windows_audio_automation_and_modulation(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=4.0)
    dur = session.timeline.bars_to_seconds(4.0)

    # Track 1: pre-rendered audio + smooth volume automation + LFO pan modulation
    vol_lane = AutomationLane.from_pairs([(0.0, -12.0), (16.0, 0.0)], curve="linear")
    session.add_track(
        "pad",
        _sine_buf(220.0, dur, amp=0.2),
        volume_automation=vol_lane,
        modulations=[
            ModulationRoute(target="pan", source=LFO("4n", waveform="sine"), depth=0.5)
        ],
    )
    # Track 2: trigger track + envelope follower on Track 1 gain_db
    session.add_track("trig", _sine_buf(110.0, dur, amp=0.2))
    session.modulations.append(
        ModulationRoute(
            target="pad.gain_db",
            source=EnvelopeFollower(attack_ms=5.0, release_ms=40.0),
            trigger="trig",
            depth=-3.0,
        )
    )
    # Universal AutomationClip on pad width spanning beats 4..12
    session.add_clip(
        "pad",
        AutomationClip(
            lane=AutomationLane.from_pairs([(0.0, 0.5), (8.0, 1.5)], curve="linear"),
            target="pad.width",
            start_beat=4.0,
            length_beats=8.0,
        ),
    )

    full = session.render(tmp_path / "full", skip_mastering=True, save_track_stems=False)
    sliced = session.render(
        tmp_path / "sliced",
        start_bar=1,
        end_bar=3,
        skip_mastering=True,
        save_track_stems=False,
    )
    assert isinstance(full, RenderBundle) and isinstance(sliced, RenderBundle)

    s0 = session.timeline.bars_to_samples(1.0)
    s1 = session.timeline.bars_to_samples(3.0)
    assert sliced.mix.num_samples == s1 - s0
    # After envelope follower warmup (first ~2000 samples), sliced pad stem matches full slice closely
    assert np.allclose(
        sliced.stems["pad"].data[:, 3000:],
        full.stems["pad"].data[:, s0 + 3000 : s1],
        atol=1e-3,
    )


def test_render_range_with_warped_audioclip(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=4.0)
    src = _sine_buf(330.0, 2.0, amp=0.3)
    warped = AudioClip(
        source=src,
        start_beat=0.0,
        warp_markers=[(0.0, 0.0), (1.0, 1.5), (2.0, 3.0)],
    )
    session.add_track("warped", clips=[warped])

    bundle = session.render(
        tmp_path / "warped_slice", start_bar=1, end_bar=2, draft=True
    )
    assert isinstance(bundle, RenderBundle)
    assert bundle.mix.num_samples == session.timeline.bars_to_samples(1.0)
    assert np.all(np.isfinite(bundle.mix.data))
    assert np.max(np.abs(bundle.mix.data)) > 0.05


def test_draft_mode_skips_mastering_and_preserves_existing_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vibewhl.core.session as session_mod

    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("master_bus() must not be called in draft/skip_mastering mode")

    monkeypatch.setattr(session_mod, "master_bus", _boom)

    session = Session(bpm=120.0, bars=1.0)
    dur = session.timeline.bars_to_seconds(1.0)
    # Hot signal (> 0 dBFS) to test fast peak guard
    session.add_track("hot", _sine_buf(440.0, dur, amp=1.8))

    out_dir = tmp_path / "draft_out"
    bundle = session.render(out_dir, draft=True, ceiling_dbtp=-1.0)
    assert isinstance(bundle, RenderBundle)
    assert not called
    assert (out_dir / "mix.wav").exists()
    assert not (out_dir / "stems").exists()
    assert bundle.stems_dir is None
    assert "hot" in bundle.stems
    ceil_lin = float(10.0 ** (-1.0 / 20.0))
    assert float(np.max(np.abs(bundle.mix.data))) <= ceil_lin + 1e-5

    # Pre-existing stems/ directory must NOT be deleted when save_track_stems=False / draft=True
    existing_stems = out_dir / "stems"
    existing_stems.mkdir()
    sentinel = existing_stems / "keep_me.wav"
    sentinel.write_bytes(b"sentinel")
    bundle2 = session.render(out_dir, draft=True)
    assert isinstance(bundle2, RenderBundle)
    assert sentinel.exists()
    assert sentinel.read_bytes() == b"sentinel"
    assert bundle2.stems_dir is None

    # Explicit override save_track_stems=["hot"] with draft=True writes stems while skipping master_bus
    bundle3 = session.render(out_dir, draft=True, save_track_stems=["hot"])
    assert isinstance(bundle3, RenderBundle)
    assert bundle3.stems_dir == out_dir / "stems"
    assert sorted(p.name for p in bundle3.stems_dir.iterdir()) == ["hot.wav"]


def test_selective_save_track_stems(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    dur = session.timeline.bars_to_seconds(1.0)
    session.add_track("kick", _sine_buf(60.0, dur, amp=0.25))
    session.add_track("bass", _sine_buf(110.0, dur, amp=0.2))
    session.add_track("lead", _sine_buf(440.0, dur, amp=0.15))

    # Selective list
    out_sel = tmp_path / "sel"
    bundle = session.render(
        out_sel, save_track_stems=["kick"], skip_mastering=True
    )
    assert isinstance(bundle, RenderBundle)
    assert bundle.stems_dir == out_sel / "stems"
    assert sorted(p.name for p in bundle.stems_dir.iterdir()) == ["kick.wav"]
    assert set(bundle.stems) == {"kick", "bass", "lead"}

    # Single string
    out_str = tmp_path / "single"
    bundle_str = session.render(
        out_str, save_track_stems="bass", skip_mastering=True
    )
    assert isinstance(bundle_str, RenderBundle)
    assert bundle_str.stems_dir == out_str / "stems"
    assert sorted(p.name for p in bundle_str.stems_dir.iterdir()) == ["bass.wav"]

    # Default writes all track stems
    out_all = tmp_path / "all"
    bundle_all = session.render(out_all, skip_mastering=True)
    assert isinstance(bundle_all, RenderBundle)
    assert bundle_all.stems_dir == out_all / "stems"
    assert sorted(p.name for p in bundle_all.stems_dir.iterdir()) == [
        "bass.wav",
        "kick.wav",
        "lead.wav",
    ]


def test_render_options_dataclass(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=4.0)
    session.playlist.add_section("hook", 4.0, 8.0)
    dur = session.timeline.bars_to_seconds(4.0)
    session.add_track("synth", _sine_buf(330.0, dur, amp=0.2))

    events: list[RenderProgress] = []
    opts = RenderOptions(
        section="hook",
        draft=True,
        on_progress=events.append,
    )
    bundle = session.render(tmp_path / "opts_out", options=opts)
    assert isinstance(bundle, RenderBundle)
    assert bundle.mix.num_samples == session.timeline.beats_to_samples(8.0)
    assert bundle.stems_dir is None
    assert len(events) > 0


def test_validate_and_dry_run_catch_errors_without_file_writes(tmp_path: Path) -> None:
    # 1. Valid session: zero synthesis, zero file writes
    valid = Session(bpm=120.0, bars=2.0)
    valid.playlist.add_section("verse", 0.0, 4.0)
    spy = _SpySynth()
    valid.add_instrument_track("keys", spy, pattern=Pattern().add_note(60, 0.0, 1.0))

    val_report = valid.validate(section="verse")
    assert isinstance(val_report, ValidationReport)
    assert val_report.ok is True
    assert val_report.errors == []
    assert val_report.section == "verse"
    assert val_report.active_tracks == ["keys"]
    assert val_report.num_samples == valid.timeline.beats_to_samples(4.0)
    assert spy.call_count == 0

    dry_dir = tmp_path / "dry_valid"
    dry_report = valid.render(dry_dir, section="verse", dry_run=True)
    assert isinstance(dry_report, ValidationReport)
    assert dry_report.ok is True
    assert not dry_dir.exists()
    assert spy.call_count == 0

    # 2. Invalid session with multiple errors: bus cycle, unknown section, missing instrument,
    #    invalid modulation target, invalid master_look
    bad = Session(bpm=120.0, bars=2.0)
    bad.add_bus("a", output_bus="b")
    bad.add_bus("b", output_bus="a")
    bad.add_track("no_inst", clips=[PatternClip(Pattern().add_note(60, 0.0, 1.0), 0.0)])
    bad.modulations.append(
        ModulationRoute(target="ghost_track.gain_db", source=LFO("4n"))
    )

    bad_dir = tmp_path / "dry_bad"
    report = bad.render(
        bad_dir, section="missing_sec", master_look="nonexistent_look", dry_run=True
    )
    assert isinstance(report, ValidationReport)
    assert report.ok is False
    assert not bad_dir.exists()
    joined = "\n".join(report.errors)
    assert "Unknown master look" in joined
    assert "Unknown section 'missing_sec'" in joined
    assert "Bus routing cycle detected" in joined
    assert "has PatternClips but no instrument" in joined
    assert "ghost_track" in joined

    with pytest.raises(ValueError):
        bad.validate(section="missing_sec", raise_on_error=True)


def test_on_progress_monotonic_events_all_stages(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    dur = session.timeline.bars_to_seconds(1.0)
    session.add_bus("drums", gain_db=-1.0)
    session.add_aux("verb", fx=FXChain().gain(-6.0))
    session.add_track("kick", _sine_buf(60.0, dur, amp=0.3), bus="drums")
    session.add_track("bass", _sine_buf(110.0, dur, amp=0.25), sends={"verb": -6.0})
    session.add_sidechain(target="bass", trigger="kick")
    session.master_fx = FXChain().highpass(30.0)
    session.post_master_fx = FXChain().gain(0.0)

    events: list[RenderProgress] = []
    bundle = session.render(
        tmp_path / "prog",
        save_bus_stems=True,
        write_report=True,
        skip_mastering=True,
        on_progress=events.append,
    )
    assert isinstance(bundle, RenderBundle)

    # Check stage ordering
    seen_stages: list[str] = []
    for ev in events:
        if not seen_stages or seen_stages[-1] != ev.stage:
            seen_stages.append(ev.stage)
    assert seen_stages == ["tracks", "sidechains", "buses", "mastering", "export"]

    # Check strict monotonicity 1..total within every stage
    by_stage: dict[str, list[RenderProgress]] = {}
    for ev in events:
        by_stage.setdefault(ev.stage, []).append(ev)

    for stage, stage_events in by_stage.items():
        totals = {ev.total for ev in stage_events}
        assert len(totals) == 1, f"Inconsistent total in stage {stage}"
        total = stage_events[0].total
        assert [ev.completed for ev in stage_events] == list(range(1, total + 1))
        assert stage_events[-1].fraction == pytest.approx(1.0)
        assert all(ev.item for ev in stage_events)
