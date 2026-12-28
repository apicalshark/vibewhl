"""Wave 5 regression tests: Synth voice loops, DrumSynth, Autosampler, Modulation FX, Loudness/Analysis/A-B, HPSS & YIN."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np

from vibewhl.assembly import Session
from vibewhl.core._loudness import (
    measure_dialogue_gated_lkfs_array,
    measure_noise_floor_dbfs_array,
)
from vibewhl.core.analysis import (
    _REF_AB_CACHE,
    AudioAnalyzer,
    analyze_audio,
    compare_to_reference,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    lookup_table_f32,
    synth_harmonic_series_attack_from_phase,
    synth_harmonic_series_env_power_from_phase,
    warp_phase_f32,
)
from vibewhl.core.musical_analysis import analyze_musical
from vibewhl.core.reverse_engineer import analyze_reference_timbre
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.transcription import audio_to_midi
from vibewhl.fx.effects import rotary_speaker, vibrato
from vibewhl.instruments.aquanode_synths_ext import (
    VitaSynth,
    WarpOscSynth,
    _build_wavetable,
    _lookup_table,
    _warp_phase,
)
from vibewhl.instruments.autosampler import AutoSampleConfig, auto_sample
from vibewhl.instruments.downspout_physical_drums import BoreSynth, MokaSynth
from vibewhl.instruments.drum_synth import DrumSynth, ds_patch
from vibewhl.instruments.swtd_physical import (
    FluegelschlagSynth,
    HeisseLuftSynth,
    NachteuleSynth,
    PequodSynth,
    SaitensprungSynth,
    SandmanSynth,
    TrauerklossSynth,
)

# ---------------------------------------------------------------------------
# 1. swtd_physical.py — harmonic/modal JIT & hoisted body filters
# ---------------------------------------------------------------------------


def test_swtd_physical_harmonic_kernels_and_hoisted_body() -> None:
    # Verify attack-enveloped harmonic kernel matches exact float64 formula
    n = 4096
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    phase = 2.0 * np.pi * 220.0 * t
    weights = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float64)
    taus = np.array([0.02, 0.028, 0.036, 0.044], dtype=np.float64)
    got = synth_harmonic_series_attack_from_phase(phase, weights, taus)
    expected = np.zeros(n, dtype=np.float64)
    for k in range(4):
        expected += weights[k] * (1.0 - np.exp(-t / taus[k])) * np.sin((k + 1) * phase)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, atol=2e-5, rtol=1e-4)

    # Verify all optimized swtd_physical synths render finite, non-silent stereo audio
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=48 + (i % 12), velocity=96, start_beat=i * 0.25, duration_beats=0.5
        )
        for i in range(12)
    ]
    for cls in (
        PequodSynth,
        HeisseLuftSynth,
        FluegelschlagSynth,
        NachteuleSynth,
        SaitensprungSynth,
        TrauerklossSynth,
        SandmanSynth,
    ):
        buf = cls().render(notes, timeline=tl)
        assert buf.data.dtype == np.float32
        assert buf.data.shape[0] == 2
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-3


# ---------------------------------------------------------------------------
# 2. aquanode_synths_ext.py — float32 _warp_phase & mipmapped _lookup_table
# ---------------------------------------------------------------------------


def test_aquanode_warp_phase_and_mipmapped_lookup_f32() -> None:
    frac = np.linspace(0.0, 0.999, 2048, dtype=np.float32)
    for mode in ("bend", "sync", "asym", "quantize", "fold", "squeeze", "pulse"):
        out = _warp_phase(frac, mode, 0.6)
        assert out.dtype == np.float32
        assert out.shape == frac.shape
        assert np.all(np.isfinite(out))
        assert float(np.min(out)) >= -1e-5
        assert float(np.max(out)) <= 1.0 + 1e-5
    np.testing.assert_allclose(
        warp_phase_f32(frac, "bend", 0.5),
        np.power(np.clip(frac, 1e-7, 1.0), 2.25),
        atol=1e-5,
    )

    # Verify _lookup_table preserves Wave 3 FFT bandlimiting at high frequency
    saw = _build_wavetable("saw", size=256)
    t = np.arange(4096, dtype=np.float64) / float(SAMPLE_RATE)
    # 6000 Hz saw -> only 3 harmonics below 0.45*48000 = 21600 Hz
    hi = _lookup_table(saw, 6000.0 * t)
    assert hi.dtype == np.float32
    spec = np.abs(np.fft.rfft(hi))
    freqs = np.fft.rfftfreq(hi.size, d=1.0 / SAMPLE_RATE)
    # Fundamental at 6000 Hz should dominate any aliased energy between 1000..4500 Hz
    fund_e = float(np.max(spec[(freqs >= 5800) & (freqs <= 6200)]))
    alias_e = float(np.max(spec[(freqs >= 1000) & (freqs <= 4500)]))
    assert fund_e > alias_e * 20.0
    assert lookup_table_f32(saw, np.zeros(0, dtype=np.float32)).size == 0

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60 + i, velocity=100, start_beat=i * 0.25, duration_beats=0.5)
        for i in range(8)
    ]
    for cls in (VitaSynth, WarpOscSynth):
        buf = cls().render(notes, timeline=tl)
        assert buf.data.dtype == np.float32
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-3


# ---------------------------------------------------------------------------
# 3. downspout_physical_drums.py — BoreSynth & _modal_strike
# ---------------------------------------------------------------------------


def test_downspout_bore_and_modal_strike_fidelity() -> None:
    n = 4096
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    ph = 2.0 * np.pi * 196.0 * t
    env = np.linspace(0.0, 1.0, n, dtype=np.float32)
    weights = 1.0 / np.power(np.arange(1, 11, dtype=np.float64), 1.1)
    got = synth_harmonic_series_env_power_from_phase(
        ph, env, weights, base_exp=0.7, step_exp=0.22
    )
    expected = np.zeros(n, dtype=np.float64)
    for h in range(1, 11):
        expected += (
            weights[h - 1]
            * np.power(env.astype(np.float64), 0.7 + 0.22 * (h - 1))
            * np.sin(h * ph)
        )
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, atol=2e-5, rtol=1e-4)

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=52 + (i % 8), velocity=100, start_beat=i * 0.25, duration_beats=0.4
        )
        for i in range(16)
    ]
    bore_buf = BoreSynth().render(notes, timeline=tl)
    moka_buf = MokaSynth().render(notes, timeline=tl)
    for buf in (bore_buf, moka_buf):
        assert buf.data.dtype == np.float32
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-3


# ---------------------------------------------------------------------------
# 4. DrumSynth — hit caching & skipping per-pad full-song buffers
# ---------------------------------------------------------------------------


def test_drum_synth_256_hit_groove_fast_and_stems_pad_fx() -> None:
    tl = Timeline(bpm=128.0)
    pitches = (36, 38, 42, 46, 39, 45)
    notes = [
        NoteEvent(
            pitch=pitches[i % len(pitches)],
            velocity=100 if (i % 2 == 0) else 80,
            start_beat=i * 0.25,
            duration_beats=0.2,
        )
        for i in range(256)
    ]
    ds = DrumSynth()
    tracemalloc.start()
    t0 = time.perf_counter()
    buf = ds.render(notes, timeline=tl)
    elapsed_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert buf.data.dtype == np.float32
    assert np.all(np.isfinite(buf.data))
    assert float(np.max(np.abs(buf.data))) > 0.05
    # Should be far below the old ~4.94s / 191 MB bottleneck
    assert elapsed_s < 3.0
    assert peak_bytes < 90 * 1024 * 1024

    # Verify per-pad FX and multi-out stems still route properly
    ds_fx = DrumSynth(
        patches={36: ds_patch("kick"), 38: ds_patch("snare")},
        pad_fx={38: lambda b: b.apply_gain_db(-6.0)},
        pad_output_bus={36: "kick_bus", 38: "snare_bus"},
    )
    stem_notes = [n for n in notes[:16] if n.pitch in (36, 38)]
    stems = ds_fx.render_stems(stem_notes, timeline=tl)
    assert set(stems.keys()) == {"kick_bus", "snare_bus"}
    assert all(float(np.max(np.abs(b.data))) > 1e-3 for b in stems.values())


# ---------------------------------------------------------------------------
# 5. Autosampler — thread-safe parallel rendering & bounded backpressure
# ---------------------------------------------------------------------------


def test_autosampler_thread_safe_parallel_and_faust_guard(tmp_path: Path) -> None:
    inst = WarpOscSynth()
    assert getattr(inst, "_thread_safe", False) is True
    assert getattr(DrumSynth(), "_thread_safe", False) is True

    cfg = AutoSampleConfig(
        name="wave5_warp",
        low_note=60,
        high_note=66,
        note_step=3,
        velocity_layers=(64, 110),
        note_duration_s=0.12,
        tail_s=0.05,
        max_workers=2,
        detect_loop=False,
    )
    res = auto_sample(inst, tmp_path / "out", cfg)
    assert res.sfz_path.is_file()
    assert len(res.sample_paths) == 6
    assert all(p.is_file() for p in res.sample_paths)


# ---------------------------------------------------------------------------
# 6. rotary_speaker & vibrato — chunked float32 continuity & low memory
# ---------------------------------------------------------------------------


def test_rotary_speaker_and_vibrato_chunked_continuity_and_memory() -> None:
    # Span multiple 65536-sample chunks (3.0s = 144,000 samples)
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)
    tone = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1200.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([tone, tone]))

    tracemalloc.start()
    rot = rotary_speaker(buf, speed="fast", mix=1.0)
    _, pk_rot = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    vib = vibrato(buf, rate_hz=5.5, depth_cents=30.0, stereo_phase_deg=90.0, mix=1.0)
    _, pk_vib = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    for out, pk in ((rot, pk_rot), (vib, pk_vib)):
        assert out.data.shape == (2, n)
        assert out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))
        # No discontinuity/click at chunk boundary 65536
        boundary_jump = float(np.max(np.abs(np.diff(out.data[:, 65530:65542], axis=1))))
        assert boundary_jump < 0.12
        # Peak memory stays tiny (< 35 MiB for 3s stereo)
        assert pk < 35 * 1024 * 1024


# ---------------------------------------------------------------------------
# 7 & 8. Dialogue-gated LKFS, Noise floor & AudioAnalyzer streaming
# ---------------------------------------------------------------------------


def test_dialogue_lkfs_denormal_tail_and_analyzer_streaming() -> None:
    # 1.5s speech-band 500 Hz tone + 4.0s exact silence tail (tests denormal protection)
    n_tone = int(1.5 * SAMPLE_RATE)
    n_sil = int(4.0 * SAMPLE_RATE)
    t = np.arange(n_tone, dtype=np.float32) / np.float32(SAMPLE_RATE)
    tone = (0.12 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    mono = np.concatenate([tone, np.zeros(n_sil, dtype=np.float32)])
    data = np.vstack([mono, mono])

    t0 = time.perf_counter()
    dlg = measure_dialogue_gated_lkfs_array(data, SAMPLE_RATE)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert -35.0 < dlg < -12.0
    assert elapsed_ms < 250.0

    nf = measure_noise_floor_dbfs_array(data, SAMPLE_RATE)
    assert nf <= -100.0

    # AudioAnalyzer gating include_dialogue_lkfs=False vs True
    buf = AudioBuffer(data)
    rep_no_dlg = analyze_audio(buf, true_peak_dbtp=0.0, include_dialogue_lkfs=False)
    assert rep_no_dlg.dialogue_gated_lkfs is None
    rep_with_dlg = analyze_audio(buf, true_peak_dbtp=0.0, include_dialogue_lkfs=True)
    assert rep_with_dlg.dialogue_gated_lkfs is not None
    assert abs(rep_with_dlg.dialogue_gated_lkfs - dlg) < 0.01

    # Verify streaming STFT summary matches full STFT reduction
    az = AudioAnalyzer()
    full_stft = az._compute_lr_stft(data)
    assert full_stft is not None
    full_pow = az._reduce_lr_stft_power(full_stft)
    stream_sum = az._stream_lr_stft_summary(data)
    assert stream_sum is not None
    np.testing.assert_allclose(stream_sum[0], full_pow[0], rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(stream_sum[3], full_pow[4], rtol=1e-4, atol=1e-7)

    # Verify chunked click detector catches impulse right across 65536 chunk boundary
    click_data = np.zeros((2, 140000), dtype=np.float32)
    click_data[0, 65536] = 0.85
    max_j, clicks = az._detect_clicks(click_data)
    assert max_j >= 0.84
    assert clicks == 1


# ---------------------------------------------------------------------------
# 9. Reference A/B fast metrics & safe reference cache
# ---------------------------------------------------------------------------


def test_reference_ab_fast_metrics_and_cache(tmp_path: Path) -> None:
    _REF_AB_CACHE.clear()
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)
    sig_mix = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sig_ref = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    mix_buf = AudioBuffer(np.vstack([sig_mix, sig_mix]))
    ref_buf = AudioBuffer(np.vstack([sig_ref, sig_ref]))

    ref_wav = tmp_path / "ref.wav"
    ref_buf.save_wav(ref_wav)

    comp1 = compare_to_reference(mix_buf, reference=ref_wav)
    assert len(_REF_AB_CACHE) == 1
    comp2 = compare_to_reference(mix_buf, reference=ref_wav)
    assert len(_REF_AB_CACHE) == 1
    assert comp1.integrated_lufs_delta == comp2.integrated_lufs_delta
    assert comp1.third_octave_deltas_db == comp2.third_octave_deltas_db

    # Session.compare_ab works and matches loudness cleanly
    sess = Session(bpm=120.0)
    sess.set_reference(ref_buf)
    ab = sess.compare_ab(mix=mix_buf)
    assert ab.loudness_matched is True
    assert abs(ab.comparison.integrated_lufs_delta) < 0.05


# ---------------------------------------------------------------------------
# 10. HPSS in musical_analysis & reverse_engineer
# ---------------------------------------------------------------------------


def test_hpss_f32_in_key_detection_and_reverse_engineer() -> None:
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)
    # C major triad (C4, E4, G4)
    chord = (
        0.2 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.18 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.18 * np.sin(2.0 * np.pi * 392.00 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([chord, chord]))

    mus = analyze_musical(buf)
    assert mus.key is not None
    assert mus.key.tonic == "C"
    assert mus.key.mode == "major"

    ref_info = analyze_reference_timbre(buf)
    assert ref_info["hp_ratio_db"] > 5.0
    assert ref_info["spectral_centroid_hz"] > 200.0


# ---------------------------------------------------------------------------
# 11. Melody transcription via deterministic librosa.yin
# ---------------------------------------------------------------------------


def test_transcribe_melody_yin_accuracy_and_noise_rejection() -> None:
    sr = SAMPLE_RATE
    # 4-note melody: C4 (60), E4 (64), G4 (67), C5 (72), 0.4s each
    pitches_expected = [60, 64, 67, 72]
    segs = []
    for p in pitches_expected:
        f = 440.0 * (2.0 ** ((p - 69) / 12.0))
        t = np.arange(int(0.4 * sr), dtype=np.float32) / np.float32(sr)
        env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (0.4 - t) / 0.02)
        segs.append((0.35 * np.sin(2.0 * np.pi * f * t) * env).astype(np.float32))
    mono = np.concatenate(segs)
    buf = AudioBuffer(np.vstack([mono, mono]))

    # Warm up one-time librosa/Numba import + JIT compilation before timing steady-state runtime.
    audio_to_midi(buf, mode="melody", bpm=120.0)

    t0 = time.perf_counter()
    res = audio_to_midi(buf, mode="melody", bpm=120.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    got_pitches = [n.pitch for n in res.notes]
    for p in pitches_expected:
        assert p in got_pitches
    assert elapsed_ms < 500.0

    # Silence should yield zero notes
    sil_res = audio_to_midi(AudioBuffer.silence(sr), mode="melody", bpm=120.0)
    assert sil_res.notes == []
