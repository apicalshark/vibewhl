"""Tests for Session.render_preview() and warped AudioClip Playlist.slice_range()."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    LFO,
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    DrumKit,
    EnvelopeFollower,
    FXChain,
    MacroKnob,
    NoteEvent,
    Pattern,
    PatternClip,
    Playlist,
    PreviewResult,
    Session,
    Synth,
    Timeline,
    measure_true_peak_dbtp,
)


def _rms(buf: AudioBuffer) -> float:
    return float(np.sqrt(np.mean(buf.data.astype(np.float64) ** 2)))


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.4) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _pulse_buf(
    tl: Timeline,
    total_beats: float,
    hit_beats: list[float],
    hit_dur_sec: float = 0.08,
    freq_hz: float = 100.0,
    amp: float = 0.9,
) -> AudioBuffer:
    total = tl.beats_to_samples(total_beats)
    data = np.zeros((2, total), dtype=np.float32)
    hit_len = round(hit_dur_sec * SAMPLE_RATE)
    t = np.arange(hit_len, dtype=np.float64) / SAMPLE_RATE
    env = np.exp(-t * 35.0)
    wave = (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    for b in hit_beats:
        s0 = tl.beats_to_samples(b)
        s1 = min(total, s0 + hit_len)
        if s1 > s0:
            data[0, s0:s1] += wave[: s1 - s0]
            data[1, s0:s1] += wave[: s1 - s0]
    return AudioBuffer(data)


def test_render_preview_range_selectors_and_validation() -> None:
    session = Session(bpm=120.0, bars=8.0, beats_per_bar=4)
    tl = session.timeline
    session.playlist.sections.add_section("Intro", 0.0, 8.0)
    session.playlist.sections.add_section("Chorus", 8.0, 16.0)
    session.add_track("tone", _sine_buf(220.0, tl.bars_to_seconds(8.0), amp=0.3))

    # section selector
    res_sec = session.render_preview(section="Chorus", preroll_beats=4.0)
    assert isinstance(res_sec, PreviewResult)
    assert res_sec.audio is res_sec.mix
    assert res_sec.out_path is None
    assert res_sec.mastered is False
    assert res_sec.audio.data.shape == (2, tl.beats_to_samples(16.0))
    assert res_sec.audio.data.dtype == np.float32
    assert res_sec.audio.sample_rate == SAMPLE_RATE
    assert res_sec.start_beat == pytest.approx(8.0)
    assert res_sec.end_beat == pytest.approx(24.0)
    assert res_sec.preroll_beats == pytest.approx(4.0)

    # bars selector
    res_bars = session.render_preview(bars=(2, 4), preroll_beats=2.0)
    assert res_bars.audio.num_samples == tl.bars_to_samples(2.0)
    assert res_bars.start_beat == pytest.approx(8.0)
    assert res_bars.end_beat == pytest.approx(16.0)

    # beats selector with pre-roll clamped at beat 0
    res_beats = session.render_preview(beats=(2.0, 6.0), preroll_beats=4.0)
    assert res_beats.audio.num_samples == tl.beats_to_samples(4.0)
    assert res_beats.preroll_beats == pytest.approx(2.0)

    # default (no selector) renders full session
    res_full = session.render_preview()
    assert res_full.audio.num_samples == session.total_samples

    # Validation errors before rendering
    with pytest.raises(ValueError, match="at most one"):
        session.render_preview(section="Chorus", bars=(0, 2))
    with pytest.raises(ValueError, match="at most one"):
        session.render_preview(bars=(0, 2), beats=(0.0, 4.0))
    with pytest.raises(ValueError, match="end > start"):
        session.render_preview(bars=(4, 4))
    with pytest.raises(ValueError, match="end > start"):
        session.render_preview(bars=(4, 2))
    with pytest.raises(ValueError, match=">= 0"):
        session.render_preview(bars=(-1, 2))
    with pytest.raises(ValueError, match="end > start"):
        session.render_preview(beats=(8.0, 4.0))
    with pytest.raises(ValueError, match="preroll_beats"):
        session.render_preview(bars=(0, 2), preroll_beats=-1.0)
    with pytest.raises(KeyError, match="Bridge"):
        session.render_preview(section="Bridge")
    with pytest.raises(KeyError, match="nonexistent"):
        session.render_preview(bars=(0, 2), tracks=["nonexistent"])


def test_render_preview_preroll_preserves_reverb_tail_and_sidechain() -> None:
    session = Session(bpm=120.0, bars=6.0)
    tl = session.timeline
    session.playlist.sections.add_section("Intro", 0.0, 8.0)
    session.playlist.sections.add_section("Drop", 8.0, 8.0)

    # Hit at beat 7.5 (just before Drop at beat 8.0) feeds a convolution reverb aux.
    hit_buf = _pulse_buf(tl, 24.0, hit_beats=[7.5], hit_dur_sec=0.1, freq_hz=440.0)
    session.add_aux(
        "hall",
        fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0),
    )
    session.add_track("stab", hit_buf, sends={"hall": 0.0})

    with_preroll = session.render_preview(section="Drop", preroll_beats=4.0)
    no_preroll = session.render_preview(section="Drop", preroll_beats=0.0)

    # First 0.25s of Drop should contain the incoming reverb tail with preroll > 0.
    head = round(0.25 * SAMPLE_RATE)
    rms_with = float(np.sqrt(np.mean(with_preroll.audio.data[:, :head] ** 2)))
    rms_without = float(np.sqrt(np.mean(no_preroll.audio.data[:, :head] ** 2)))
    assert rms_with > 1e-3
    assert rms_without < 1e-6

    # Sidechain envelope warmed up across boundary:
    sc_session = Session(bpm=120.0, bars=4.0)
    sc_tl = sc_session.timeline
    kick_buf = _pulse_buf(sc_tl, 16.0, hit_beats=[7.9], hit_dur_sec=0.12, amp=0.95)
    bass_buf = _sine_buf(80.0, sc_tl.bars_to_seconds(4.0), amp=0.5)
    sc_session.add_track("drums", kick_buf)
    sc_session.add_track("bass", bass_buf)
    sc_session.add_sidechain(
        target="bass",
        trigger="drums",
        threshold_db=-30.0,
        ratio=10.0,
        attack_ms=2.0,
        release_ms=200.0,
    )

    sc_with = sc_session.render_preview(
        bars=(2, 3), tracks=["bass"], preroll_beats=4.0
    )
    sc_without = sc_session.render_preview(
        bars=(2, 3), tracks=["bass"], preroll_beats=0.0
    )
    # First 50ms of bar 2 should be noticeably ducked when pre-roll captured the beat 7.9 kick.
    win = round(0.05 * SAMPLE_RATE)
    rms_sc_with = float(np.sqrt(np.mean(sc_with.audio.data[:, :win] ** 2)))
    rms_sc_without = float(np.sqrt(np.mean(sc_without.audio.data[:, :win] ** 2)))
    assert rms_sc_with < rms_sc_without * 0.7


def test_warped_audioclip_slice_range_and_render_preview() -> None:
    tl = Timeline(bpm=120.0)
    src = _sine_buf(330.0, 2.0, amp=0.4)
    clip = AudioClip(
        source=src,
        start_beat=0.0,
        warp_markers=[(0.0, 0.0), (1.0, 1.5), (2.0, 3.0)],
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    pl = Playlist()
    pl.add_clip("vox", clip)

    # Playlist.slice_range() should render-and-trim instead of raising ValueError.
    sliced_pl = pl.slice_range(2.0, 4.0, timeline=tl)
    sliced_clips = sliced_pl.clips_for("vox")
    assert len(sliced_clips) == 1
    assert isinstance(sliced_clips[0], AudioClip)
    assert sliced_clips[0].warp_markers is None

    full_rendered = clip.render_segment(tl)
    s0 = tl.beats_to_samples(2.0)
    s1 = tl.beats_to_samples(4.0)
    expected = full_rendered.data[:, s0:s1]
    actual = sliced_clips[0].render_segment(tl).data
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, atol=1e-6)

    # Also works end-to-end inside Session.render_preview().
    session = Session(bpm=120.0, bars=4.0)
    session.add_track("vox", clips=[clip])
    preview = session.render_preview(beats=(2.0, 4.0), preroll_beats=0.0)
    assert preview.audio.data.shape == expected.shape
    assert np.allclose(preview.audio.data, expected, atol=1e-6)


def test_render_preview_legacy_audio_automation_tempo_and_modulation() -> None:
    session = Session(
        bpm=120.0,
        bars=6.0,
        tempo_points=[(0.0, 120.0), (8.0, 120.0), (16.0, 140.0), (24.0, 140.0)],
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(6.0)
    tone = _sine_buf(220.0, dur_sec, amp=0.4)
    lead = _sine_buf(440.0, tl.beats_to_seconds(12.0), amp=0.3)

    session.add_bus(
        "music",
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -6.0), (16.0, 0.0), (24.0, -3.0)], curve="linear"
        ),
    )
    session.add_track(
        "pad",
        tone,
        bus="music",
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -12.0), (12.0, 0.0), (24.0, -6.0)], curve="linear"
        ),
        pan_automation=AutomationLane.from_pairs(
            [(0.0, -0.5), (24.0, 0.5)], curve="linear"
        ),
    )
    session.add_track("lead", lead, offset_beats=6.0, bus="music")
    session.add_modulation("pad.pan", LFO("sine", rate_hz=0.5, depth=0.25))
    macro = MacroKnob("energy", value=0.6)
    macro.add_route("lead.gain_db", min_value=-6.0, max_value=0.0)
    session.add_macro(macro)

    # Full unmastered reference from the same mix graph
    full_raw, _, _ = session._render_mix_graph(
        tl, session.total_samples, bus_order=session._bus_order(tl)
    )
    s0 = tl.bars_to_samples(2.0)
    s1 = tl.bars_to_samples(4.0)
    expected = full_raw.data[:, s0:s1]

    preview = session.render_preview(bars=(2, 4), preroll_beats=4.0)
    assert preview.audio.data.shape == expected.shape
    max_diff = float(np.max(np.abs(preview.audio.data - expected)))
    assert max_diff < 1e-4


def test_render_preview_track_subset_sidechain_and_envelope_follower() -> None:
    session = Session(bpm=120.0, bars=4.0)
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(4.0)

    # Drums at 2000 Hz (distinct high frequency to detect any leakage)
    drums_buf = _pulse_buf(
        tl,
        16.0,
        hit_beats=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
        hit_dur_sec=0.12,
        freq_hz=2000.0,
        amp=0.9,
    )
    # Constant bass at 80 Hz
    bass_buf = _sine_buf(80.0, dur_sec, amp=0.5)
    # Unrelated synth track that should not be mixed in
    pad_buf = _sine_buf(600.0, dur_sec, amp=0.5)

    session.add_track("drums", drums_buf)
    session.add_track("bass", bass_buf)
    session.add_track("pad", pad_buf)
    session.add_sidechain(
        target="bass",
        trigger="drums",
        threshold_db=-30.0,
        ratio=10.0,
        attack_ms=2.0,
        release_ms=100.0,
    )

    # Preview only bass over bars 1..3
    preview = session.render_preview(bars=(1, 3), tracks=["bass"], preroll_beats=2.0)
    assert preview.tracks == ["bass"]

    # 1. Verify bass is ducked compared to an unducked bass track.
    unducked = Session(bpm=120.0, bars=4.0)
    unducked.add_track("bass", bass_buf)
    unducked_preview = unducked.render_preview(bars=(1, 3), preroll_beats=2.0)
    assert _rms(preview.audio) < _rms(unducked_preview.audio) * 0.92

    # 2. Verify neither drums (2000 Hz) nor pad (600 Hz) leaked into the bass-only preview.
    mono = preview.audio.data[0]
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / SAMPLE_RATE)
    energy_80 = float(np.max(spec[(freqs >= 70) & (freqs <= 90)]))
    energy_600 = float(np.max(spec[(freqs >= 580) & (freqs <= 620)]))
    energy_2000 = float(np.max(spec[(freqs >= 1950) & (freqs <= 2050)]))
    assert energy_80 > 100.0
    assert energy_600 < energy_80 * 0.01
    assert energy_2000 < energy_80 * 0.01

    # 3. Also test bus-level sidechain trigger resolution + EnvelopeFollower trigger
    bus_session = Session(bpm=120.0, bars=4.0)
    bus_session.add_bus("drum_bus")
    bus_session.add_bus("bass_bus")
    bus_session.add_track("kick", drums_buf, bus="drum_bus")
    bus_session.add_track("bass", bass_buf, bus="bass_bus")
    bus_session.add_sidechain(
        target="bass_bus",
        trigger="drum_bus",
        threshold_db=-30.0,
        ratio=10.0,
        attack_ms=2.0,
        release_ms=100.0,
    )
    bus_session.add_modulation(
        "bass.pan",
        EnvelopeFollower(attack_ms=5.0, release_ms=80.0),
        trigger="kick",
        depth=0.2,
    )
    bus_prev = bus_session.render_preview(bars=(1, 3), tracks=["bass"])
    assert _rms(bus_prev.audio) < _rms(unducked_preview.audio) * 0.92
    # Kick must not leak into bus_prev
    mono_b = bus_prev.audio.data[0]
    spec_b = np.abs(np.fft.rfft(mono_b))
    e80_b = float(np.max(spec_b[(freqs >= 70) & (freqs <= 90)]))
    e2000_b = float(np.max(spec_b[(freqs >= 1950) & (freqs <= 2050)]))
    assert e2000_b < e80_b * 0.01


def test_render_preview_disk_hygiene_and_master_option(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=4.0)
    tl = session.timeline
    session.add_track("tone", _sine_buf(220.0, tl.bars_to_seconds(4.0), amp=0.25))

    # out_path=None writes zero files or directories
    before = set(tmp_path.iterdir())
    res_mem = session.render_preview(bars=(0, 2), out_path=None)
    after = set(tmp_path.iterdir())
    assert res_mem.out_path is None
    assert before == after

    # out_path writes ONLY that single WAV file atomically
    out_wav = tmp_path / "scratch" / "excerpt.wav"
    res_file = session.render_preview(bars=(0, 2), out_path=out_wav)
    assert res_file.out_path == out_wav
    assert out_wav.is_file()
    assert not (tmp_path / "scratch" / "stems").exists()
    assert not (tmp_path / "scratch" / "bus_stems").exists()
    assert not (tmp_path / "scratch" / "mix.wav").exists()
    assert sorted(p.name for p in out_wav.parent.iterdir()) == ["excerpt.wav"]
    loaded = AudioBuffer.load_wav(out_wav)
    assert loaded.num_samples == res_file.audio.num_samples

    # master=True applies mastering and respects ceiling_dbtp
    res_mastered = session.render_preview(
        bars=(0, 2), master=True, target_lufs=-14.0, ceiling_dbtp=-1.0
    )
    assert res_mastered.mastered is True
    assert measure_true_peak_dbtp(res_mastered.audio) <= -0.9
    # Unmastered vs mastered should differ in level
    assert abs(_rms(res_mastered.audio) - _rms(res_mem.audio)) > 1e-3


def test_render_preview_does_not_mutate_session() -> None:
    session = Session(
        bpm=124.0,
        bars=8.0,
        tempo_points=[(0.0, 124.0), (16.0, 130.0)],
    )
    session.playlist.sections.add_section("Chorus", 8.0, 8.0)
    tl = session.timeline
    session.add_track("a", _sine_buf(220.0, tl.bars_to_seconds(8.0), amp=0.2))
    session.add_track("b", _sine_buf(330.0, tl.bars_to_seconds(8.0), amp=0.2))
    before_inspect = session.inspect()

    _ = session.render_preview(section="Chorus", tracks=["a"], preroll_beats=4.0)
    assert session.inspect() == before_inspect


def test_render_preview_64_bar_4_track_performance() -> None:
    """Acceptance criterion: 8-bar preview of a 64-bar 4-track session completes in < 3s."""
    session = Session(bpm=124.0, bars=64.0)
    session.playlist.sections.add_section("Chorus", 64.0, 32.0)  # bars 16..24

    drum_notes: list[NoteEvent] = []
    bass_notes: list[NoteEvent] = []
    pad_notes: list[NoteEvent] = []
    lead_notes: list[NoteEvent] = []
    for bar in range(64):
        base = bar * 4.0
        for beat in range(4):
            drum_notes.append(
                NoteEvent(pitch=36, start_beat=base + beat, duration_beats=0.5, velocity=110)
            )
        bass_notes.append(
            NoteEvent(pitch=36 + (bar % 4) * 2, start_beat=base, duration_beats=3.5, velocity=100)
        )
        pad_notes.append(
            NoteEvent(pitch=60 + (bar % 4) * 2, start_beat=base, duration_beats=3.8, velocity=80)
        )
        lead_notes.append(
            NoteEvent(pitch=72 + (bar % 7), start_beat=base + 0.5, duration_beats=1.0, velocity=95)
        )

    session.add_aux(
        "hall",
        fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0),
    )
    session.add_track(
        "drums",
        instrument=DrumKit(),
        clips=[PatternClip(pattern=Pattern(notes=drum_notes), start_beat=0.0)],
    )
    session.add_track(
        "bass",
        instrument=Synth("reese_bass"),
        clips=[PatternClip(pattern=Pattern(notes=bass_notes), start_beat=0.0)],
        fx=FXChain().lowpass(240.0),
    )
    session.add_track(
        "pad",
        instrument=Synth("supersaw"),
        clips=[PatternClip(pattern=Pattern(notes=pad_notes), start_beat=0.0)],
        sends={"hall": -10.0},
    )
    session.add_track(
        "lead",
        instrument=Synth("pluck"),
        clips=[PatternClip(pattern=Pattern(notes=lead_notes), start_beat=0.0)],
        sends={"hall": -12.0},
    )
    session.add_sidechain(target="bass", trigger="drums", ratio=5.0)

    # Warm up Faust JIT compilation once if needed, then measure preview latency.
    t0 = time.perf_counter()
    res = session.render_preview(section="Chorus", preroll_beats=4.0)
    elapsed = time.perf_counter() - t0

    expected_samples = session.timeline.beats_to_samples(
        96.0
    ) - session.timeline.beats_to_samples(64.0)
    assert res.audio.num_samples == expected_samples
    assert _rms(res.audio) > 1e-4
    assert elapsed < 3.0, f"8-bar preview took {elapsed:.2f}s (expected < 3.0s)"


def test_render_preview_master_chain_and_master_look_parity(tmp_path: Path) -> None:
    from vibewhl.fx.master import MASTER_LOOKS

    session = Session(bpm=120.0, bars=2.0)
    tl = session.timeline
    session.add_track("tone", _sine_buf(220.0, tl.bars_to_seconds(2.0), amp=0.25))

    custom_chain = FXChain().highpass(60.0).gain(2.0)

    # Preview with master=True and custom master_chain matches Session.render() on same window
    prev_chain = session.render_preview(
        bars=(0, 2),
        master=True,
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_chain=custom_chain,
    )
    full_chain = session.render(
        tmp_path / "full_chain",
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_chain=custom_chain,
    )
    assert prev_chain.mastered is True
    assert prev_chain.audio.shape == full_chain.mix.shape
    assert np.allclose(prev_chain.audio.data, full_chain.mix.data, atol=1e-5)

    # Passing FXChain via master_look behaves identically to master_chain
    prev_look_chain = session.render_preview(
        bars=(0, 2),
        master=True,
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_look=custom_chain,
    )
    assert np.allclose(prev_look_chain.audio.data, prev_chain.audio.data, atol=1e-6)

    # Passing a MasterLook instance works identically to passing its string name
    look_name = next(iter(MASTER_LOOKS))
    look_obj = MASTER_LOOKS[look_name]
    prev_look_obj = session.render_preview(
        bars=(0, 2),
        master=True,
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_look=look_obj,
    )
    prev_look_str = session.render_preview(
        bars=(0, 2),
        master=True,
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_look=look_name,
    )
    assert np.allclose(prev_look_obj.audio.data, prev_look_str.audio.data, atol=1e-6)

    # Validation errors when master=True
    with pytest.raises(ValueError, match="not both"):
        session.render_preview(
            bars=(0, 2),
            master=True,
            master_look=look_name,
            master_chain=custom_chain,
        )
    with pytest.raises(TypeError, match="FXChain"):
        session.render_preview(
            bars=(0, 2),
            master=True,
            master_chain="not_a_chain",  # type: ignore[arg-type]
        )


def test_render_preview_master_parity_with_session_render(tmp_path: Path) -> None:
    """render_preview(master=True) matches Session.render loudness, 8x TP, and sub-bass width."""
    from scipy import signal

    from vibewhl.fx.master import (
        MASTER_LOOKS,
        _measure_integrated_lufs,
        build_master_look_chain,
    )

    def _sub_width(buf: AudioBuffer) -> float:
        sos = signal.butter(4, 120.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        low = signal.sosfiltfilt(sos, buf.data.astype(np.float64), axis=1)
        seg = low[:, 2048:-2048]
        mid = 0.5 * (seg[0] + seg[1])
        side = 0.5 * (seg[0] - seg[1])
        return float(np.sqrt(np.mean(side**2))) / (float(np.sqrt(np.mean(mid**2))) + 1e-12)

    session = Session(bpm=120.0, bars=2.0, master_width=1.4, master_gain_db=2.5)
    n = session.total_samples
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    left = (
        0.24 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3200.0 * t)
    ).astype(np.float32)
    right = (
        0.24 * np.sin(2.0 * np.pi * 55.0 * t + 0.5)
        + 0.14 * np.sin(2.0 * np.pi * 392.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3600.0 * t)
    ).astype(np.float32)
    session.add_track("mix", AudioBuffer(np.vstack([left, right])))
    post_fx = FXChain().gain(1.5)

    # 1. Parity with master_look="warm_tape" + master_width + master_gain_db + post_master_fx
    bundle = session.render(
        tmp_path / "full_look",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        master_look="warm_tape",
        post_master_fx=post_fx,
    )
    prev = session.render_preview(
        master=True,
        preroll_beats=0.0,
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        master_look="warm_tape",
        post_master_fx=post_fx,
    )

    lufs_render = _measure_integrated_lufs(bundle.mix)
    lufs_prev = _measure_integrated_lufs(prev.audio)
    tp_render = measure_true_peak_dbtp(bundle.mix, oversample=8, quality="VHQ")
    tp_prev = measure_true_peak_dbtp(prev.audio, oversample=8, quality="VHQ")

    assert abs(lufs_prev - (-10.5)) <= 0.15
    assert tp_prev <= -1.0
    assert abs(lufs_prev - lufs_render) <= 1e-3
    assert abs(tp_prev - tp_render) <= 1e-3
    assert abs(_sub_width(prev.audio) - _sub_width(bundle.mix)) <= 1e-3
    assert _sub_width(prev.audio) < 0.05

    # 2. Parity with master_chain=FXChain and master_look=FXChain / MasterLook
    custom_chain = build_master_look_chain(MASTER_LOOKS["punchy"])
    bundle_chain = session.render(
        tmp_path / "full_chain",
        target_lufs=-11.0,
        ceiling_dbtp=-1.0,
        master_chain=custom_chain,
        post_master_fx=post_fx,
    )
    prev_chain = session.render_preview(
        master=True,
        preroll_beats=0.0,
        target_lufs=-11.0,
        ceiling_dbtp=-1.0,
        master_chain=custom_chain,
        post_master_fx=post_fx,
    )
    prev_look_chain = session.render_preview(
        master=True,
        preroll_beats=0.0,
        target_lufs=-11.0,
        ceiling_dbtp=-1.0,
        master_look=custom_chain,
        post_master_fx=post_fx,
    )
    prev_look_obj = session.render_preview(
        master=True,
        preroll_beats=0.0,
        target_lufs=-11.0,
        ceiling_dbtp=-1.0,
        master_look=MASTER_LOOKS["punchy"],
        post_master_fx=post_fx,
    )

    assert np.allclose(prev_chain.audio.data, bundle_chain.mix.data, atol=1e-5)
    assert np.allclose(prev_look_chain.audio.data, bundle_chain.mix.data, atol=1e-5)
    assert abs(_measure_integrated_lufs(prev_look_obj.audio) - (-11.0)) <= 0.15
    assert measure_true_peak_dbtp(prev_look_obj.audio, oversample=8, quality="VHQ") <= -1.0

    # Passing both master_look and master_chain raises ValueError
    with pytest.raises(ValueError, match="not both"):
        session.render_preview(
            master=True,
            master_look="warm_tape",
            master_chain=custom_chain,
        )


def test_render_preview_master_window_sliced_modulations() -> None:
    """render_preview(master=True) applies window-sliced master.gain_db, master.width, and post_master FX modulations."""
    from vibewhl.fx.master import _measure_integrated_lufs

    sess = Session(bpm=120.0, bars=4.0)
    n = sess.total_samples
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = (
        0.22 * np.sin(2.0 * np.pi * 300.0 * t) + 0.18 * np.sin(2.0 * np.pi * 5000.0 * t)
    ).astype(np.float32)
    right = (
        0.22 * np.sin(2.0 * np.pi * 360.0 * t) + 0.18 * np.sin(2.0 * np.pi * 5500.0 * t)
    ).astype(np.float32)
    sess.add_track("synth", AudioBuffer(np.vstack([left, right])))
    sess.post_master_fx = FXChain().lowpass(8000.0)

    # Modulations span bars 1..3 (beats 4..12)
    sess.add_modulation(
        "master.gain_db",
        AutomationLane.from_pairs([(4.0, -8.0), (12.0, 4.0)]),
        mode="replace",
    )
    sess.add_modulation(
        "master.width",
        AutomationLane.from_pairs([(4.0, 0.0), (12.0, 1.8)]),
        mode="replace",
    )
    sess.add_modulation(
        "post_master.fx:0.cutoff_hz",
        AutomationLane.from_pairs([(4.0, 600.0), (12.0, 12000.0)]),
        mode="replace",
    )

    prev = sess.render_preview(
        bars=(1, 3),
        preroll_beats=2.0,
        master=True,
        target_lufs=-11.0,
        ceiling_dbtp=-1.0,
    )
    assert measure_true_peak_dbtp(prev.audio, oversample=8, quality="VHQ") <= -1.0
    assert abs(_measure_integrated_lufs(prev.audio) - (-11.0)) <= 0.15

    m = prev.audio.num_samples
    q1 = prev.audio.data[:, int(0.05 * m) : int(0.25 * m)]
    q4 = prev.audio.data[:, int(0.75 * m) : int(0.95 * m)]

    rms_q1 = float(np.sqrt(np.mean(q1**2)))
    rms_q4 = float(np.sqrt(np.mean(q4**2)))
    assert rms_q4 > rms_q1 * 1.8

    side_q1 = float(np.sqrt(np.mean((0.5 * (q1[0] - q1[1])) ** 2)))
    mid_q1 = float(np.sqrt(np.mean((0.5 * (q1[0] + q1[1])) ** 2))) + 1e-12
    side_q4 = float(np.sqrt(np.mean((0.5 * (q4[0] - q4[1])) ** 2)))
    mid_q4 = float(np.sqrt(np.mean((0.5 * (q4[0] + q4[1])) ** 2))) + 1e-12
    assert (side_q4 / mid_q4) > (side_q1 / mid_q1) * 3.0


def test_render_preview_no_deprecation_warnings_and_preserves_bus_trim_db(
    tmp_path: Path,
) -> None:
    """Clean preview emits zero DeprecationWarnings and preserves Bus.trim_db through non-linear FX."""
    session = Session(bpm=120.0, bars=1.0, beats_per_bar=4)
    dur = session.timeline.bars_to_seconds(1.0)
    sine = _sine_buf(220.0, dur, amp=0.5)
    session.add_bus(
        "sub",
        trim_db=-12.0,
        fader_db=-3.0,
        fx=FXChain().distortion(drive_db=24.0),
    )
    session.add_track("lead", sine, trim_db=-2.0, fader_db=-1.0, bus="sub")

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        preview = session.render_preview(bars=(0, 1))

    dep_warnings = [w for w in rec if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f"Unexpected DeprecationWarnings: {[str(w.message) for w in dep_warnings]}"

    full = session.render(tmp_path / "full", bypass_mastering=True)
    assert np.allclose(preview.audio.data, full.mix.data, atol=1e-5)

    # Confirm Bus.trim_db actually affects pre-FX drive in preview output.
    session_no_trim = Session(bpm=120.0, bars=1.0, beats_per_bar=4)
    session_no_trim.add_bus(
        "sub",
        trim_db=0.0,
        fader_db=-3.0,
        fx=FXChain().distortion(drive_db=24.0),
    )
    session_no_trim.add_track("lead", sine, trim_db=-2.0, fader_db=-1.0, bus="sub")
    preview_no_trim = session_no_trim.render_preview(bars=(0, 1))
    assert abs(_rms(preview.audio) - _rms(preview_no_trim.audio)) > 0.05
