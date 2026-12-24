"""Tests for beat-synced AudioClip warping, Rubber Band warp modes, and .dawproject Warps."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import librosa
import numpy as np
import pytest

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.playlist import AudioClip, Playlist, clip_summary
from vibewhl.core.timeline import Timeline
from vibewhl.instruments.sampler import VALID_WARP_MODES, time_stretch


def _percussive_loop(bpm: float = 120.0, beats: int = 4) -> AudioBuffer:
    """Synthesize a crisp 4-beat stereo percussive click/drum loop at ``bpm``."""
    spb = 60.0 / bpm
    total_samples = round(beats * spb * SAMPLE_RATE)
    data = np.zeros((2, total_samples), dtype=np.float32)
    hit_len = round(0.04 * SAMPLE_RATE)
    t = np.arange(hit_len, dtype=np.float64) / SAMPLE_RATE
    # Sharp attack transient + 140 Hz body with fast decay
    hit = (0.9 * np.sin(2.0 * np.pi * 140.0 * t) * np.exp(-t / 0.006)).astype(
        np.float32
    )
    hit[:8] += np.linspace(0.0, 0.25, 8, dtype=np.float32)
    for b in range(beats):
        pos = round(b * spb * SAMPLE_RATE)
        end = min(total_samples, pos + hit_len)
        data[0, pos:end] += hit[: end - pos]
        data[1, pos:end] += hit[: end - pos]
    return AudioBuffer(data)


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def test_beat_warped_clip_matches_constant_140bpm_and_ramp_within_1ms() -> None:
    """4-beat 120 BPM clip follows 140 BPM and 120->160 BPM ramp within 1 ms."""
    loop = _percussive_loop(bpm=120.0, beats=4)
    clip = AudioClip(
        source=loop,
        start_beat=0.0,
        source_bpm=120.0,
        follow_tempo=True,
        warp_mode="beats",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )

    # Constant 140 BPM
    tl_140 = Timeline(bpm=140.0)
    expected_140_sec = tl_140.beats_to_seconds(4.0)
    seg_140 = clip.render_segment(tl_140)
    assert abs(clip.segment_duration_seconds(tl_140) - expected_140_sec) < 1e-6
    assert abs(seg_140.duration_seconds - expected_140_sec) < 0.001
    assert seg_140.num_samples == tl_140.beats_to_samples(4.0)

    # Piecewise-linear 120 -> 160 BPM ramp over 4 beats
    tl_ramp = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (4.0, 160.0)])
    expected_ramp_sec = tl_ramp.beats_to_seconds(4.0)
    seg_ramp = clip.render_segment(tl_ramp)
    assert abs(clip.segment_duration_seconds(tl_ramp) - expected_ramp_sec) < 1e-6
    assert abs(seg_ramp.duration_seconds - expected_ramp_sec) < 0.001
    assert seg_ramp.num_samples == tl_ramp.beats_to_samples(4.0)
    assert np.all(np.isfinite(seg_ramp.data))


def test_beats_mode_preserves_stereo_coherence_and_transients_vs_librosa() -> None:
    """Stretching percussive loop at rate=0.8 in beats mode preserves punch and L/R coherence."""
    loop = _percussive_loop(bpm=120.0, beats=4)
    rate = 0.8

    rb_out = time_stretch(loop, rate=rate, mode="beats")
    lib_l = librosa.effects.time_stretch(loop.data[0], rate=rate)
    lib_r = librosa.effects.time_stretch(loop.data[1], rate=rate)
    lib_len = min(len(lib_l), len(lib_r))
    lib_out = np.vstack([lib_l[:lib_len], lib_r[:lib_len]])

    peak_in = float(np.max(np.abs(loop.data)))
    rb_peak = float(np.max(np.abs(rb_out.data)))
    lib_peak = float(np.max(np.abs(lib_out)))

    rb_drop = max(0.0, 1.0 - rb_peak / peak_in)
    lib_drop = max(0.0, 1.0 - lib_peak / peak_in)

    # Rubber Band beats mode keeps transient peak drop under 15% and outperforms librosa
    assert rb_drop < 0.15, (
        f"Expected <15% peak drop in beats mode, got {rb_drop * 100:.1f}%"
    )
    assert rb_peak > lib_peak, (
        f"Expected beats mode peak ({rb_peak:.3f}) > librosa peak ({lib_peak:.3f}); "
        f"drops: rb={rb_drop * 100:.1f}%, lib={lib_drop * 100:.1f}%"
    )

    # Stereo L/R phase coherence on identical L/R percussive material
    corr = float(np.corrcoef(rb_out.data[0], rb_out.data[1])[0, 1])
    assert corr > 0.99, f"Expected stereo L/R correlation > 0.99, got {corr:.4f}"

    # Check 10%-peak transient width around beat 2 (at 0.5s / 0.8 = 0.625s)
    def _transient_width(sig: np.ndarray, center_sec: float) -> int:
        c = round(center_sec * SAMPLE_RATE)
        win = np.abs(sig[max(0, c - 2400) : min(len(sig), c + 2400)])
        p = float(np.max(win))
        above = np.where(win >= 0.1 * p)[0]
        return int(above[-1] - above[0]) if len(above) >= 2 else 0

    rb_width = _transient_width(rb_out.data[0], 0.625)
    lib_width = _transient_width(lib_out[0], 0.625)
    assert rb_width < lib_width, (
        f"Expected beats mode transient width ({rb_width}) < librosa ({lib_width})"
    )


@pytest.mark.parametrize("mode", VALID_WARP_MODES)
@pytest.mark.parametrize("num_samples", [1, 16, 64, 256, 1024, 24000])
def test_all_warp_modes_stereo_and_short_buffers(mode: str, num_samples: int) -> None:
    """All five warp modes run cleanly on stereo and short buffers without crashes or NaNs."""
    t = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
    left = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    right = (0.5 * np.cos(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([left, right]))

    out_scalar = time_stretch(buf, rate=0.8, mode=mode)  # type: ignore[arg-type]
    assert out_scalar.data.shape[0] == 2
    assert out_scalar.num_samples > 0
    assert out_scalar.data.dtype == np.float32
    assert np.all(np.isfinite(out_scalar.data))

    curve = np.linspace(0.85, 1.25, num_samples, dtype=np.float64)
    out_curve = time_stretch(buf, rate=curve, mode=mode)  # type: ignore[arg-type]
    assert out_curve.data.shape[0] == 2
    assert out_curve.num_samples > 0
    assert out_curve.data.dtype == np.float32
    assert np.all(np.isfinite(out_curve.data))


def test_repitch_mode_shifts_pitch_proportionally() -> None:
    """Repitch mode at rate=2.0 halves duration and doubles pitch (440 Hz -> 880 Hz)."""
    tone = _sine_buf(440.0, 1.0, amp=0.5)
    out = time_stretch(tone, rate=2.0, mode="repitch")
    assert abs(out.num_samples - SAMPLE_RATE // 2) <= 16
    seg = out.data[0, 1000 : out.num_samples - 1000].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / SAMPLE_RATE)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 880.0) < 10.0, (
        f"Expected ~880 Hz in repitch mode, got {peak_hz:.1f} Hz"
    )


def test_custom_beat_warp_markers_on_tones_and_complex_modes() -> None:
    """Custom (source_sec, dest_beat) markers conform to session tempo and preserve pitch."""
    tone = _sine_buf(440.0, 2.0, amp=0.5)
    tl = Timeline(bpm=150.0)
    for mode in ("tones", "complex"):
        clip = AudioClip(
            source=tone,
            start_beat=2.0,
            beat_warp_markers=[(0.0, 0.0), (1.0, 1.5), (2.0, 4.0)],
            warp_mode=mode,  # type: ignore[arg-type]
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            declick=False,
        )
        assert clip.end_beat_for(tl) == pytest.approx(6.0)
        rendered = clip.render_segment(tl)
        expected_samples = tl.beats_to_samples(6.0) - tl.beats_to_samples(2.0)
        assert rendered.num_samples == expected_samples
        assert np.all(np.isfinite(rendered.data))
        mid = rendered.data[
            0, rendered.num_samples // 4 : (3 * rendered.num_samples) // 4
        ]
        spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid))))
        freqs = np.fft.rfftfreq(len(mid), d=1.0 / SAMPLE_RATE)
        peak_hz = float(freqs[int(np.argmax(spec))])
        assert abs(peak_hz - 440.0) < 20.0, (
            f"{mode}: expected ~440 Hz, got {peak_hz:.1f} Hz"
        )


def test_playlist_slice_and_metadata_preserve_beat_warp_settings() -> None:
    """Playlist.slice_range and metadata export keep beat-warping and tempo-sync intact."""
    loop = _percussive_loop(bpm=120.0, beats=4)
    clip_follow = AudioClip(
        source=loop,
        start_beat=0.0,
        source_bpm=120.0,
        follow_tempo=True,
        warp_mode="beats",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    clip_markers = AudioClip(
        source=loop,
        start_beat=0.0,
        beat_warp_markers=[(0.0, 0.0), (1.0, 2.0), (2.0, 4.0)],
        follow_tempo=True,
        warp_mode="tones",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    pl = Playlist()
    pl.add_clip("drums", clip_follow)
    pl.add_clip("vox", clip_markers)

    # Metadata export includes beat-warp settings
    tl_120 = Timeline(bpm=120.0)
    drums_meta = clip_summary(clip_follow, timeline=tl_120)
    assert drums_meta["source_bpm"] == pytest.approx(120.0)
    assert drums_meta["follow_tempo"] is True
    assert drums_meta["warp_mode"] == "beats"
    vox_meta = clip_summary(clip_markers, timeline=tl_120)
    assert vox_meta["warp_mode"] == "tones"
    assert vox_meta["beat_warp_markers"] == [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]

    # Slice beats 1..3 and verify tempo-sync still adapts when rendered at 150 BPM
    sliced = pl.slice_range(1.0, 3.0, timeline=tl_120)
    s_drums = sliced.clips_for("drums")[0]
    s_vox = sliced.clips_for("vox")[0]
    assert isinstance(s_drums, AudioClip)
    assert isinstance(s_vox, AudioClip)
    assert s_drums.follow_tempo is True
    assert s_drums.source_bpm == pytest.approx(120.0)
    assert s_drums.warp_mode == "beats"
    assert s_vox.beat_warp_markers is not None
    assert s_vox.warp_mode == "tones"
    assert s_vox.beat_warp_markers[-1][1] == pytest.approx(2.0)

    tl_150 = Timeline(bpm=150.0)
    assert s_drums.render_segment(tl_150).num_samples == tl_150.beats_to_samples(2.0)
    assert s_vox.render_segment(tl_150).num_samples == tl_150.beats_to_samples(2.0)


def test_dawproject_roundtrip_beat_warps_and_stretch_rate(tmp_path: Path) -> None:
    """Export/import preserves timeUnit='beats', markers, stretch_rate, and tempo conformance."""
    loop = _percussive_loop(bpm=120.0, beats=4)
    sess = Session(bpm=120.0, bars=2.0, title="warp_roundtrip")
    sess.add_track(
        "drums",
        clips=[
            AudioClip(
                source=loop,
                start_beat=0.0,
                beat_warp_markers=[(0.0, 0.0), (1.0, 2.0), (2.0, 4.0)],
                follow_tempo=True,
                warp_mode="beats",
                fade_in_ms=0.0,
                fade_out_ms=0.0,
                declick=False,
            )
        ],
    )
    sess.add_track(
        "stretched",
        clips=[
            AudioClip(
                source=loop,
                start_beat=0.0,
                stretch_rate=1.25,
                fade_in_ms=0.0,
                fade_out_ms=0.0,
                declick=False,
            )
        ],
    )

    archive = tmp_path / "warped.dawproject"
    report_out = export_dawproject(sess, archive)
    # stretch_rate is now mapped to Warps instead of dropped
    assert not any("stretch_rate" in d.item for d in report_out.dropped)

    # Verify XML has timeUnit="beats" and contentTimeUnit="seconds"
    with zipfile.ZipFile(archive, "r") as zf:
        root = ET.fromstring(zf.read("project.xml"))
    warps_els = root.findall(".//Warps")
    assert len(warps_els) == 2
    for w_el in warps_els:
        assert w_el.attrib.get("timeUnit") == "beats"
        assert w_el.attrib.get("contentTimeUnit") == "seconds"

    # Import back and verify markers and duration after changing Session.bpm to 150
    imported, _ = import_dawproject(archive)
    imp_drums = imported.tracks["drums"].clips[0]
    assert isinstance(imp_drums, AudioClip)
    assert imp_drums.follow_tempo is True
    assert imp_drums.beat_warp_markers == [
        pytest.approx((0.0, 0.0), abs=1e-4),
        pytest.approx((1.0, 2.0), abs=1e-4),
        pytest.approx((2.0, 4.0), abs=1e-4),
    ]

    tl_150 = Timeline(bpm=150.0)
    rendered_150 = imp_drums.render_segment(tl_150)
    assert abs(rendered_150.duration_seconds - tl_150.beats_to_seconds(4.0)) < 0.001

    imp_stretched = imported.tracks["stretched"].clips[0]
    assert isinstance(imp_stretched, AudioClip)
    assert imp_stretched.beat_warp_markers is not None
    assert imp_stretched.beat_warp_markers[-1][1] == pytest.approx(4.0 / 1.25, abs=1e-3)


def test_dawproject_import_legacy_seconds_warps(tmp_path: Path) -> None:
    """Legacy .dawproject Warps with timeUnit='seconds' continue importing as warp_markers."""
    tone = _sine_buf(440.0, 1.0, amp=0.5)
    sess = Session(bpm=120.0, bars=1.0, title="legacy_sec_warps")
    sess.add_track(
        "pad",
        clips=[
            AudioClip(
                source=tone,
                start_beat=0.0,
                warp_markers=[(0.0, 0.0), (0.5, 0.75), (1.0, 1.5)],
                fade_in_ms=0.0,
                fade_out_ms=0.0,
                declick=False,
            )
        ],
    )
    archive = tmp_path / "legacy_warps.dawproject"
    export_dawproject(sess, archive)

    with zipfile.ZipFile(archive, "r") as zf:
        root = ET.fromstring(zf.read("project.xml"))
    warps_el = root.find(".//Warps")
    assert warps_el is not None
    assert warps_el.attrib.get("timeUnit") == "seconds"

    imported, _ = import_dawproject(archive)
    imp_pad = imported.tracks["pad"].clips[0]
    assert isinstance(imp_pad, AudioClip)
    assert imp_pad.beat_warp_markers is None
    assert imp_pad.follow_tempo is False
    assert imp_pad.warp_markers == [
        pytest.approx((0.0, 0.0), abs=1e-4),
        pytest.approx((0.5, 0.75), abs=1e-4),
        pytest.approx((1.0, 1.5), abs=1e-4),
    ]
