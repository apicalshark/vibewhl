"""Regression tests for the unified elastic audio engine, warp modes, and formant pitch."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.signal

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.playlist import AudioClip, Playlist
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.warp import (
    VALID_WARP_MODES,
    WarpMarker,
    apply_warp_markers,
    pitch_shift_buffer,
    time_stretch_buffer,
)
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.sample_library import list_samples, load_sample
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument, time_stretch


def _sine_buf(
    freq_hz: float,
    dur_sec: float,
    amp: float = 0.5,
    phase_r: float = 0.0,
) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    left = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    right = (amp * np.sin(2.0 * np.pi * freq_hz * t + phase_r)).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def _measure_dominant_freq_hz(signal_1d: np.ndarray) -> float:
    n = len(signal_1d)
    win = np.hanning(n)
    # Zero-pad 8x for sub-Hz parabolic frequency accuracy
    n_fft = 1 << (n * 8 - 1).bit_length()
    spec = np.abs(np.fft.rfft(signal_1d.astype(np.float64) * win, n=n_fft))
    idx = int(np.argmax(spec[1:]) + 1)
    if 0 < idx < len(spec) - 1:
        y0, y1, y2 = spec[idx - 1], spec[idx], spec[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        peak_bin = idx + delta
    else:
        peak_bin = float(idx)
    return peak_bin * SAMPLE_RATE / float(n_fft)


def _synthetic_vocal_buf(
    f0_hz: float = 150.0,
    dur_sec: float = 1.0,
    formants_hz: tuple[float, ...] = (700.0, 1250.0, 2600.0),
) -> AudioBuffer:
    """Create a bandlimited harmonic pulse train filtered through vocal formant resonators."""
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    src = np.zeros(n, dtype=np.float64)
    max_k = int(min(40, (SAMPLE_RATE * 0.4) / f0_hz))
    for k in range(1, max_k + 1):
        src += (1.0 / (k**0.7)) * np.sin(2.0 * np.pi * (f0_hz * k) * t)

    # Parallel vocal formant filter bank
    out = np.zeros(n, dtype=np.float64)
    for f_hz, bw_hz, gain in zip(
        formants_hz, (90.0, 130.0, 180.0), (1.0, 0.8, 0.5), strict=True
    ):
        q = f_hz / bw_hz
        b, a = scipy.signal.iirpeak(f_hz / (SAMPLE_RATE * 0.5), q)
        out += gain * scipy.signal.lfilter(b, a, src)

    peak = float(np.max(np.abs(out))) or 1.0
    mono = (0.5 * out / peak).astype(np.float32)
    return AudioBuffer(np.vstack([mono, mono]))


def _spectral_centroid_hz(signal_1d: np.ndarray) -> float:
    win = np.hanning(len(signal_1d))
    mag = np.abs(np.fft.rfft(signal_1d.astype(np.float64) * win))
    freqs = np.fft.rfftfreq(len(signal_1d), d=1.0 / SAMPLE_RATE)
    total = float(np.sum(mag))
    return float(np.sum(freqs * mag) / total) if total > 1e-12 else 0.0


# ------------------------------------------------------------------ 1. Bundled sample BPM metadata


def test_all_27_bundled_loops_report_accurate_bpm() -> None:
    beats = list_samples(category="beats", kind="audio")
    bassloops = list_samples(category="bassloops", kind="audio")
    latin = list_samples(category="latin", kind="audio")

    assert len(beats) == 13
    assert len(bassloops) == 10
    assert len(latin) == 4

    all_loops = beats + bassloops + latin
    assert len(all_loops) == 27
    for entry in all_loops:
        assert entry.bpm is not None, f"Missing BPM on {entry.id}"
        assert 80.0 <= entry.bpm <= 220.0, f"Unexpected BPM {entry.bpm} on {entry.id}"

    # Spot-check known tempos
    by_name = {e.name: e.bpm for e in all_loops}
    assert by_name["electro_beat01 - 120 BPM"] == pytest.approx(120.0)
    assert by_name["tb303_01 - 123 BPM"] == pytest.approx(123.0)
    assert by_name["latin_guitar01 - 126 BPM"] == pytest.approx(126.0)
    assert by_name["break01 - 168 BPM"] == pytest.approx(168.0)


# ------------------------------------------------------------------ 2. Tempo sync (constant + ramps)


@pytest.mark.parametrize(
    "sample_id",
    [
        "beats/electro_beat01 - 120 BPM",
        "bassloops/tb303_01 - 123 BPM",
        "latin/latin_guitar03 - 120 BPM",
    ],
)
def test_bundled_loops_tempo_sync_constant_and_ramp(sample_id: str) -> None:
    raw = load_sample(sample_id)
    clip = AudioClip(
        source=sample_id,
        start_beat=0.0,
        tempo_sync=True,
        warp_mode="beats",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    assert clip.source_bpm is not None
    natural_beats = raw.duration_seconds * (clip.source_bpm / 60.0)

    # Constant BPM change (132 BPM)
    tl_const = Timeline(bpm=132.0)
    seg_const = clip.render_segment(tl_const)
    expected_const = tl_const.beats_to_samples(natural_beats)
    assert abs(seg_const.num_samples - expected_const) <= 1
    assert seg_const.data.dtype == np.float32
    assert seg_const.data.shape[0] == 2
    assert np.all(np.isfinite(seg_const.data))

    # Piecewise Timeline.tempo_points ramp (120 -> 140 BPM)
    tl_ramp = Timeline(
        bpm=120.0,
        tempo_points=[(0.0, 120.0), (natural_beats, 140.0)],
    )
    seg_ramp = clip.render_segment(tl_ramp)
    expected_ramp = tl_ramp.beats_to_samples(natural_beats)
    assert abs(seg_ramp.num_samples - expected_ramp) <= 1
    assert np.all(np.isfinite(seg_ramp.data))


def test_session_with_tempo_ramp_and_inspect_metadata() -> None:
    sess = Session(
        bpm=132.0,
        bars=4.0,
        tempo_points=[(0.0, 132.0), (8.0, 140.0), (16.0, 140.0)],
    )
    clip = AudioClip(
        source="beats/electro_beat01 - 120 BPM",
        start_beat=0.0,
        tempo_sync=True,
        warp_mode="beats",
        transpose_semitones=2.0,
        detune_cents=-15.0,
        formant_shift=0.0,
    )
    sess.add_track("drums", clips=[clip])

    info = sess.inspect()
    clip_info = info["tracks"]["drums"]["clips"][0]
    assert clip_info["source_bpm"] == pytest.approx(120.0)
    assert clip_info["tempo_sync"] is True
    assert clip_info["warp_mode"] == "beats"
    assert clip_info["transpose_semitones"] == pytest.approx(2.0)
    assert clip_info["detune_cents"] == pytest.approx(-15.0)
    assert clip_info["formant_shift"] == pytest.approx(0.0)

    assembled = sess._assemble_track_source(
        sess.tracks["drums"], sess.timeline, sess.total_samples
    )
    assert assembled.num_samples == sess.total_samples
    assert assembled.data.dtype == np.float32
    assert np.all(np.isfinite(assembled.data))
    assert float(np.max(np.abs(assembled.data))) > 0.05


# ------------------------------------------------------------------ 3. Four warp modes + stereo phase + boundaries


@pytest.mark.parametrize("mode", VALID_WARP_MODES)
def test_all_four_warp_modes_valid_and_click_free(mode: str) -> None:
    tone = _sine_buf(440.0, 1.0, amp=0.5, phase_r=math.pi / 4.0)
    markers = [(0.0, 0.0), (0.5, 0.75), (1.0, 1.25)]
    warped = apply_warp_markers(tone, markers, mode=mode)

    expected_n = round(1.25 * SAMPLE_RATE)
    assert warped.data.shape == (2, expected_n)
    assert warped.data.dtype == np.float32
    assert np.all(np.isfinite(warped.data))

    # Check interior warp boundary at 0.75 s has no hard-paste discontinuity click
    b_idx = round(0.75 * SAMPLE_RATE)
    boundary_region = warped.data[0, b_idx - 64 : b_idx + 64]
    max_step = float(np.max(np.abs(np.diff(boundary_region))))
    # A 440 Hz sine at amp 0.5 has max theoretical sample step ~ 2*pi*440/48000*0.5 ~= 0.029
    assert max_step < 0.15, (
        f"Click/discontinuity detected in {mode} mode: max_step={max_step:.4f}"
    )


def test_complex_mode_preserves_stereo_phase_coherence() -> None:
    # 440 Hz stereo sine with exact 60-degree inter-channel phase offset
    phase_offset = math.pi / 3.0
    src = _sine_buf(440.0, 1.0, amp=0.5, phase_r=phase_offset)
    stretched = time_stretch_buffer(src, rate=0.8, mode="complex")

    # Measure inter-channel phase difference at 440 Hz in the steady middle region
    mid = stretched.data[:, SAMPLE_RATE // 4 : SAMPLE_RATE]
    spec_l = np.fft.rfft(mid[0] * np.hanning(mid.shape[1]))
    spec_r = np.fft.rfft(mid[1] * np.hanning(mid.shape[1]))
    peak_bin = int(np.argmax(np.abs(spec_l)))
    measured_phase_diff = float(np.angle(spec_r[peak_bin] * np.conj(spec_l[peak_bin])))
    err = abs(
        (measured_phase_diff - phase_offset + math.pi) % (2.0 * math.pi) - math.pi
    )
    assert err < 0.15, (
        f"Stereo phase coherence drifted: expected {phase_offset:.3f}, got {measured_phase_diff:.3f}"
    )


def test_short_warp_segment_under_256_samples_preserves_pitch() -> None:
    # A 1000 Hz tone with a tiny 180-sample (~3.75 ms) segment stretched by 0.5x
    tone = _sine_buf(1000.0, 0.05, amp=0.5)
    # Segment 1 is only 180 samples (0.00375 s -> 0.0075 s)
    markers = [(0.0, 0.0), (0.00375, 0.0075), (0.05, 0.05375)]
    warped = apply_warp_markers(tone, markers, mode="complex")
    assert warped.data.shape == (2, round(0.05375 * SAMPLE_RATE))
    assert np.all(np.isfinite(warped.data))
    # Overall dominant frequency stays ~1000 Hz (no pitch-shifting np.interp fallback)
    freq = _measure_dominant_freq_hz(warped.data[0])
    assert abs(freq - 1000.0) < 35.0


def test_repitch_mode_changes_pitch_proportionally() -> None:
    tone = _sine_buf(440.0, 1.0, amp=0.5)
    # rate=2.0 -> plays 2x faster -> pitch doubles to 880 Hz
    fast = time_stretch_buffer(tone, rate=2.0, mode="repitch")
    assert abs(fast.num_samples - round(0.5 * SAMPLE_RATE)) <= 1
    freq = _measure_dominant_freq_hz(fast.data[0, 2048:-2048])
    assert abs(freq - 880.0) < 5.0


# ------------------------------------------------------------------ 4. Pitch & formant shifting


@pytest.mark.parametrize(
    ("semitones", "detune_cents"),
    [(5.0, 0.0), (-7.0, 0.0), (12.0, 0.0), (-12.0, 0.0), (3.0, 25.0)],
)
def test_audioclip_pitch_accuracy_within_10_cents_and_exact_duration(
    semitones: float, detune_cents: float
) -> None:
    base_hz = 330.0
    src = _sine_buf(base_hz, 1.0, amp=0.5)
    clip = AudioClip(
        source=src,
        start_beat=0.0,
        transpose_semitones=semitones,
        detune_cents=detune_cents,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment()
    assert rendered.num_samples == src.num_samples

    measured_hz = _measure_dominant_freq_hz(
        rendered.data[0, SAMPLE_RATE // 4 : 3 * SAMPLE_RATE // 4]
    )
    total_semis = semitones + detune_cents / 100.0
    expected_hz = base_hz * (2.0 ** (total_semis / 12.0))
    cents_err = 1200.0 * math.log2(measured_hz / expected_hz)
    assert abs(cents_err) <= 10.0, (
        f"Pitch error {cents_err:.2f} cents exceeds +/-10 cents "
        f"(measured={measured_hz:.2f} Hz, expected={expected_hz:.2f} Hz)"
    )


@pytest.mark.parametrize("semitones", [7.0, 12.0, -7.0, -12.0])
def test_formant_preserving_pitch_keeps_spectral_envelope_stable(
    semitones: float,
) -> None:
    vocal = _synthetic_vocal_buf(f0_hz=150.0, dur_sec=0.8)
    orig_centroid = _spectral_centroid_hz(vocal.data[0, 4096:-4096])

    shifted_raw = pitch_shift_buffer(vocal, semitones, formant_shift=None)
    shifted_formant = pitch_shift_buffer(vocal, semitones, formant_shift=0.0)

    assert shifted_formant.num_samples == vocal.num_samples
    assert np.all(np.isfinite(shifted_formant.data))

    raw_centroid = _spectral_centroid_hz(shifted_raw.data[0, 4096:-4096])
    formant_centroid = _spectral_centroid_hz(shifted_formant.data[0, 4096:-4096])

    raw_err = abs(raw_centroid - orig_centroid)
    formant_err = abs(formant_centroid - orig_centroid)
    assert formant_err < raw_err, (
        f"Expected formant-preserved centroid ({formant_centroid:.1f} Hz) closer to "
        f"original ({orig_centroid:.1f} Hz) than unpreserved ({raw_centroid:.1f} Hz)"
    )


# ------------------------------------------------------------------ 5. Playlist.slice_range non-destructive slicing


def test_playlist_slice_range_tempo_synced_and_beat_warped_clips() -> None:
    tl = Timeline(bpm=132.0)
    clip = AudioClip(
        source="beats/electro_beat01 - 120 BPM",
        start_beat=0.0,
        tempo_sync=True,
        warp_mode="beats",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    pl = Playlist()
    pl.add_clip("drums", clip)

    total_beats = clip.end_beat_for(tl)
    mid_beat = total_beats / 2.0

    left_pl = pl.slice_range(0.0, mid_beat, timeline=tl)
    right_pl = pl.slice_range(mid_beat, total_beats, timeline=tl)

    left_clip = left_pl.clips_for("drums")[0]
    right_clip = right_pl.clips_for("drums")[0]
    assert isinstance(left_clip, AudioClip)
    assert isinstance(right_clip, AudioClip)
    assert left_clip.tempo_sync is True
    assert right_clip.tempo_sync is True
    assert left_clip.warp_mode == "beats"
    assert right_clip.warp_mode == "beats"

    full_render = clip.render_segment(tl)
    concat_len = (
        left_clip.render_segment(tl).num_samples
        + right_clip.render_segment(tl).num_samples
    )
    assert abs(concat_len - full_render.num_samples) <= 2

    # Beat-anchored WarpMarker slicing rebases markers non-destructively
    tone = _sine_buf(330.0, 2.0, amp=0.4)
    beat_warped = AudioClip(
        source=tone,
        start_beat=0.0,
        warp_markers=[
            WarpMarker(source_sec=0.0, dest_beat=0.0),
            WarpMarker(source_sec=1.0, dest_beat=2.0),
            WarpMarker(source_sec=2.0, dest_beat=4.0),
        ],
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    pl_w = Playlist()
    pl_w.add_clip("vox", beat_warped)
    sliced_w = pl_w.slice_range(1.0, 3.0, timeline=tl)
    s_clip = sliced_w.clips_for("vox")[0]
    assert isinstance(s_clip, AudioClip)
    assert s_clip.warp_units == "beats"
    assert s_clip.warp_markers is not None
    assert s_clip.warp_markers[0] == pytest.approx((0.0, 0.0))
    assert s_clip.warp_markers[-1][1] == pytest.approx(2.0)
    rendered_s = s_clip.render_segment(tl)
    expected_s = tl.beats_to_samples(2.0)
    assert abs(rendered_s.num_samples - expected_s) <= 2


# ------------------------------------------------------------------ 6. Sampler, BeatSlicer, and FXChain delegation


def test_sampler_beatslicer_and_fxchain_elastic_options() -> None:
    # 1. time_stretch backward compatibility + mode argument
    tone = _sine_buf(440.0, 0.5, amp=0.5)
    st = time_stretch(tone, 1.25, mode="tones")
    assert abs(st.num_samples - round(tone.num_samples / 1.25)) <= 1

    # 2. SampleInstrument with preserve_duration & formant_shift
    vocal = _synthetic_vocal_buf(f0_hz=180.0, dur_sec=0.6)
    sampler = SampleInstrument(
        vocal,
        root_note=60,
        one_shot=True,
        preserve_duration=True,
        formant_shift=0.0,
        warp_mode="complex",
    )
    pitched_raw = sampler._pitch_sample(67)  # +7 semitones
    assert pitched_raw.shape == vocal.data.shape

    # 3. BeatSlicer with tempo_sync=True on bundled BPM-tagged loop
    slicer = BeatSlicer(
        "beats/electro_beat01 - 120 BPM",
        num_slices=4,
        base_note=48,
        one_shot=True,
        tempo_sync=True,
        warp_mode="beats",
    )
    assert slicer.source_bpm == pytest.approx(120.0)
    notes = [
        NoteEvent(pitch=48 + i, start_beat=float(i), duration_beats=1.0)
        for i in range(4)
    ]
    tl_fast = Timeline(bpm=150.0)
    out = slicer.render(notes, timeline=tl_fast, duration_beats=4.0)
    assert out.num_samples == tl_fast.beats_to_samples(4.0)
    assert np.all(np.isfinite(out.data))
    assert float(np.max(np.abs(out.data))) > 0.05

    # Preset round-trip for BeatSlicer
    preset = slicer.to_preset("synced_break")
    rebuilt = BeatSlicer.from_preset(preset)
    assert rebuilt.tempo_sync is True
    assert rebuilt.source_bpm == pytest.approx(120.0)

    # 4. FXChain.pitch_shift with formant_shift and elastic algorithm
    chain = FXChain().pitch_shift(5.0, formant_shift=0.0, algorithm="complex")
    processed = chain.process(vocal)
    assert processed.num_samples == vocal.num_samples
    assert np.all(np.isfinite(processed.data))
    # Default Pedalboard path remains backward compatible
    pb_chain = FXChain().pitch_shift(5.0)
    pb_out = pb_chain.process(vocal)
    assert pb_out.num_samples == vocal.num_samples


# ------------------------------------------------------------------ 7. Continuous R3 curve, band-limited repitch, single-pass AudioPitchMap


def test_pitch_shift_buffer_curve_r3_low_ripple_no_edge_steps_and_formants() -> None:
    from vibewhl.core.warp import pitch_shift_buffer_curve

    sr = SAMPLE_RATE
    tone = _sine_buf(440.0, 1.0, amp=0.5)
    n = tone.num_samples
    curve = np.linspace(0.0, 4.0, n, dtype=np.float64)

    out = pitch_shift_buffer_curve(tone, curve, warp_mode="complex")
    assert out.num_samples == n
    assert np.all(np.isfinite(out.data))

    # Measure RMS ripple across interior 1024-sample windows (no 4096-sample Hann OLA dip)
    interior = out.data[0, 2048 : n - 2048].astype(np.float64)
    win = 1024
    win_rms = np.array(
        [
            float(np.sqrt(np.mean(interior[i : i + win] ** 2)))
            for i in range(0, len(interior) - win, win)
        ]
    )
    assert float(np.min(win_rms)) > 0.2
    ripple_db = 20.0 * np.log10(float(np.max(win_rms)) / float(np.min(win_rms)))
    assert ripple_db < 3.0, f"Excessive RMS ripple: {ripple_db:.2f} dB"

    # No raw edge overwrite step discontinuities at sample 0 or sample n-1
    step_start = abs(float(out.data[0, 1]) - float(out.data[0, 0]))
    step_end = abs(float(out.data[0, -1]) - float(out.data[0, -2]))
    assert step_start < 0.15
    assert step_end < 0.15

    # Formant preservation (0.0) and non-zero formant shift (+2.0) both succeed
    out_f0 = pitch_shift_buffer_curve(
        tone, curve, warp_mode="complex", formant_shift=0.0
    )
    out_f2 = pitch_shift_buffer_curve(
        tone, curve, warp_mode="complex", formant_shift=2.0
    )
    assert out_f0.num_samples == n and np.all(np.isfinite(out_f0.data))
    assert out_f2.num_samples == n and np.all(np.isfinite(out_f2.data))

    # Short buffer (< 256 samples) fallback
    short_tone = _sine_buf(440.0, 200 / sr, amp=0.5)
    short_curve = np.linspace(0.0, 2.0, short_tone.num_samples, dtype=np.float64)
    out_short = pitch_shift_buffer_curve(short_tone, short_curve, warp_mode="complex")
    assert out_short.num_samples == short_tone.num_samples
    assert np.all(np.isfinite(out_short.data))


def test_pitch_shift_buffer_curve_repitch_bandlimited_antialiasing() -> None:
    from vibewhl.core.warp import pitch_shift_buffer_curve

    # 1. Constant repitch curve uses soxr VHQ and tracks shifted frequency cleanly
    tone_1k = _sine_buf(1000.0, 0.5, amp=0.5)
    const_curve = np.full(tone_1k.num_samples, 7.0, dtype=np.float64)
    out_const = pitch_shift_buffer_curve(tone_1k, const_curve, warp_mode="repitch")
    assert out_const.num_samples == tone_1k.num_samples
    assert np.all(np.isfinite(out_const.data))

    # 2. Time-varying pitch-up of a 15 kHz sine by +12..+14 semitones (30..33.7 kHz > Nyquist 24 kHz)
    # Must be strongly attenuated by dynamic Kaiser-sinc anti-aliasing instead of aliasing!
    hi_tone = _sine_buf(15000.0, 0.25, amp=0.5)
    n = hi_tone.num_samples
    up_curve = np.linspace(12.0, 14.0, n, dtype=np.float64)
    out_aa = pitch_shift_buffer_curve(hi_tone, up_curve, warp_mode="repitch")
    assert out_aa.num_samples == n
    in_rms = float(np.sqrt(np.mean(hi_tone.data[0].astype(np.float64) ** 2)))
    # Measure interior where source samples are still in-bounds (rate ~2.1 -> first ~40% of buffer)
    aa_rms = float(
        np.sqrt(np.mean(out_aa.data[0, 128 : n // 3].astype(np.float64) ** 2))
    )
    assert aa_rms < in_rms * 0.05, (
        f"Expected >26 dB anti-alias attenuation, got {aa_rms / in_rms:.4f}"
    )

    # 3. Passband 1 kHz tone with gentle +1..+3 semitone ramp keeps strong clean energy
    ramp_curve = np.linspace(1.0, 3.0, tone_1k.num_samples, dtype=np.float64)
    out_pb = pitch_shift_buffer_curve(tone_1k, ramp_curve, warp_mode="repitch")
    pb_rms = float(
        np.sqrt(
            np.mean(
                out_pb.data[0, 128 : tone_1k.num_samples // 2].astype(np.float64) ** 2
            )
        )
    )
    assert pb_rms > 0.25


def test_audio_pitch_map_render_single_pass_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vibewhl.core.warp as warp_mod
    from vibewhl.core.pitch_map import AudioPitchMap, PitchNote

    tone = _sine_buf(440.0, 1.0, amp=0.5)
    calls: list[bool] = []
    orig_rb = warp_mod._rubberband_process

    def _spy_rb(*args, **kwargs):
        calls.append(isinstance(kwargs.get("pitch_semitones"), np.ndarray))
        return orig_rb(*args, **kwargs)

    monkeypatch.setattr(warp_mod, "_rubberband_process", _spy_rb)

    # Three non-overlapping in-place pitch-only notes + one muted note -> single curve pass!
    pm = AudioPitchMap(
        notes=[
            PitchNote(
                start_sec=0.05,
                end_sec=0.25,
                detected_midi=69.0,
                pitch_shift_semitones=2.0,
            ),
            PitchNote(
                start_sec=0.30,
                end_sec=0.50,
                detected_midi=69.0,
                pitch_shift_semitones=-3.0,
                gain_db=-6.0,
            ),
            PitchNote(
                start_sec=0.55,
                end_sec=0.75,
                detected_midi=69.0,
                pitch_shift_semitones=4.0,
            ),
            PitchNote(start_sec=0.80, end_sec=0.95, detected_midi=69.0, muted=True),
        ],
        sample_rate=SAMPLE_RATE,
    )
    rendered = pm.render(tone)
    assert rendered.num_samples == tone.num_samples
    assert np.all(np.isfinite(rendered.data))
    assert calls == [True], f"Expected single array-curve Rubber Band pass, got {calls}"
    # Muted region is silent
    m0, m1 = int(0.81 * SAMPLE_RATE), int(0.94 * SAMPLE_RATE)
    assert float(np.max(np.abs(rendered.data[:, m0:m1]))) < 1e-6

    # Fallback path for timing/duration/formant/overlap edits still works cleanly
    calls.clear()
    pm_mixed = AudioPitchMap(
        notes=[
            PitchNote(
                start_sec=0.10,
                end_sec=0.35,
                detected_midi=69.0,
                pitch_shift_semitones=2.0,
            ),
            PitchNote(
                start_sec=0.45,
                end_sec=0.70,
                detected_midi=69.0,
                pitch_shift_semitones=3.0,
                time_offset_sec=0.02,
                formant_shift_semitones=1.5,
            ),
        ],
        sample_rate=SAMPLE_RATE,
    )
    rendered_mixed = pm_mixed.render(tone)
    assert rendered_mixed.num_samples == tone.num_samples
    assert np.all(np.isfinite(rendered_mixed.data))
    assert True in calls and False in calls
