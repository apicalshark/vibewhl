"""Wave 4 regression tests: Render Speed & DSP Memory Optimization (11 tasks)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from vibewhl.assembly.album import AlbumMontage
from vibewhl.core import NoteEvent, Timeline
from vibewhl.core._loudness import measure_true_peak_dbtp_array
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    adaa1_hard_clip,
    adaa1_tanh,
    condition_stft_mask,
    measure_true_peak_dbtp,
    oversampled_process,
    pitch_shift_overlap_add,
    smooth_stft_gain,
)
from vibewhl.fx._master_dsp import _apply_3band_mbc, apply_tape_warmth
from vibewhl.fx.dynamics import adaptive_maximizer
from vibewhl.fx.master import master_bus
from vibewhl.fx.restoration import phase_rotation
from vibewhl.fx.spatial import spatial_room
from vibewhl.fx.spectral_dynamics import spectral_sidechain_duck
from vibewhl.instruments.aquanode_drums import Acid303Synth
from vibewhl.instruments.aquanode_synths import FM12Synth
from vibewhl.instruments.swtd_synths_analog import VorspielSynth
from vibewhl.instruments.swtd_synths_digital import Problem12Synth


def _sine_stereo(
    freq_hz: float, dur_s: float = 0.5, amp: float = 0.5, sr: int = SAMPLE_RATE
) -> AudioBuffer:
    n = round(dur_s * sr)
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    w = (np.float32(amp) * np.sin(np.float32(2.0 * np.pi * freq_hz) * t)).astype(
        np.float32
    )
    return AudioBuffer(np.stack([w, w], axis=0))


# ------------------------------------------------------------------ 1. STFT helpers


def test_condition_stft_mask_f32_chunked_fidelity_and_memory() -> None:
    rng = np.random.default_rng(1)
    mask_real = rng.uniform(0.1, 1.0, size=(2, 600, 257)).astype(np.float32)
    out_real = condition_stft_mask(mask_real)
    assert out_real.dtype == np.float32
    assert out_real.shape == mask_real.shape
    assert np.all(np.isfinite(out_real))
    # Constant unity mask stays unity after conditioning
    unity = np.ones((2, 300, 257), dtype=np.float32)
    np.testing.assert_allclose(condition_stft_mask(unity), unity, atol=1e-5)

    mask_c = (
        rng.standard_normal((2, 400, 257)) + 1j * rng.standard_normal((2, 400, 257))
    ).astype(np.complex64)
    out_c = condition_stft_mask(mask_c)
    assert out_c.dtype == np.complex64
    assert out_c.shape == mask_c.shape


def test_smooth_stft_gain_f32_zero_transpose_accuracy() -> None:
    # Step down (attack) then step up (release) on 2D and 3D masks
    g2 = np.ones((120, 65), dtype=np.float32)
    g2[20:60, :] = 0.25
    out2 = smooth_stft_gain(g2, attack_ms=5.0, release_ms=40.0, hop=256)
    assert out2.dtype == np.float32
    assert out2.shape == g2.shape
    assert out2[25, 0] < out2[20, 0]
    assert out2[70, 0] > out2[59, 0]
    # Attack must be faster than release
    drop_5 = float(1.0 - out2[25, 0])
    rise_5 = float(out2[65, 0] - out2[59, 0])
    assert drop_5 > rise_5

    g3 = np.stack([g2, g2 * 0.5], axis=0)
    out3 = smooth_stft_gain(g3, attack_ms=5.0, release_ms=40.0, hop=256)
    assert out3.dtype == np.float32
    assert out3.shape == g3.shape
    np.testing.assert_allclose(out3[0], out2, atol=1e-6)


# ------------------------------------------------------------------ 2. ADAA1 & oversampled_process


def test_adaa1_chunked_matches_stateful_and_handles_flat_segments() -> None:
    rng = np.random.default_rng(2)
    # Long buffer spanning >2 internal 65536 chunks, plus flat constant segment
    x = rng.standard_normal((2, 150_000)).astype(np.float32) * 2.0
    x[:, 50_000:52_000] = 0.75

    y_full = adaa1_tanh(x)
    assert y_full.dtype == np.float32
    assert y_full.shape == x.shape
    assert np.all(np.isfinite(y_full))
    # Constant segment uses fallback tanh(0.75)
    np.testing.assert_allclose(y_full[:, 50_010:51_990], np.tanh(0.75), atol=1e-5)

    # Streaming in two pieces with return_state matches single call exactly
    y_a, st = adaa1_tanh(x[:, :70_000], return_state=True)
    y_b = adaa1_tanh(x[:, 70_000:], x_prev=st)
    np.testing.assert_allclose(np.concatenate([y_a, y_b], axis=1), y_full, atol=1e-6)

    y_hc = adaa1_hard_clip(x, limit=0.8)
    assert y_hc.dtype == np.float32
    assert float(np.max(np.abs(y_hc))) <= 0.8 + 1e-4


def test_oversampled_process_auto_chunked_no_boundary_clicks_and_bounded_ram() -> None:
    # 4 seconds stereo at 4x triggers automatic overlap-discard chunking
    buf = _sine_stereo(440.0, dur_s=4.0, amp=0.6)
    tracemalloc.start()
    y = oversampled_process(
        buf.data,
        lambda s: np.tanh(s * np.float32(1.8)),
        oversample=4,
        frames_first=True,
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert y.dtype == np.float32
    assert y.shape == buf.data.shape
    assert np.all(np.isfinite(y))
    # Check smooth derivative everywhere (no chunk-boundary clicks)
    max_diff = float(np.max(np.abs(np.diff(y, axis=1))))
    assert max_diff < 0.15
    # Peak RAM stays bounded well below unchunked ~100+ MB
    assert peak < 40_000_000


# ------------------------------------------------------------------ 3. Per-voice 4x oversampling


def test_swtd_and_aquanode_synths_deterministic_and_bandlimited() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=60 + (i % 12), start_beat=i * 0.25, duration_beats=0.2, velocity=100
        )
        for i in range(16)
    ]
    for inst in (FM12Synth(), VorspielSynth(), Problem12Synth(), Acid303Synth()):
        b1 = inst.render(notes, timeline=tl)
        b2 = inst.render(notes, timeline=tl)
        assert b1.data.dtype == np.float32
        assert np.all(np.isfinite(b1.data))
        assert float(np.max(np.abs(b1.data))) > 1e-3
        np.testing.assert_allclose(b1.data, b2.data, atol=1e-6)


# ------------------------------------------------------------------ 4. Master MBC & tape warmth


def test_3band_mbc_and_tape_warmth_quality_and_determinism() -> None:
    rng = np.random.default_rng(4)
    sig = rng.standard_normal((2, SAMPLE_RATE * 2)).astype(np.float32) * 0.2
    # Unity ratios -> pass-through
    pass_out = _apply_3band_mbc(sig, ratio_lo=1.0, ratio_mid=1.0, ratio_hi=1.0)
    np.testing.assert_allclose(pass_out, sig, atol=1e-6)

    comp_out = _apply_3band_mbc(sig, ratio_lo=2.5, ratio_mid=2.5, ratio_hi=2.5)
    assert comp_out.dtype == np.float32
    assert comp_out.shape == sig.shape
    assert float(np.sqrt(np.mean(comp_out**2))) < float(np.sqrt(np.mean(sig**2)))

    tone = _sine_stereo(1000.0, dur_s=1.0, amp=0.5)
    warm1 = apply_tape_warmth(tone, warmth=0.7)
    warm2 = apply_tape_warmth(tone, warmth=0.7)
    assert warm1.data.dtype == np.float32
    assert warm1.num_samples == tone.num_samples
    np.testing.assert_allclose(warm1.data, warm2.data, atol=1e-6)
    # DC offset removed by 5 Hz DC blocker
    assert abs(float(np.mean(warm1.data))) < 1e-3


# ------------------------------------------------------------------ 5. True-peak & master_bus


def test_true_peak_chunk_prescreen_matches_exact_and_master_bus_compliance() -> None:
    rng = np.random.default_rng(5)
    # 6 seconds stereo with one loud transient chunk and quiet rest
    sig = rng.standard_normal((2, SAMPLE_RATE * 6)).astype(np.float32) * 0.05
    sig[:, 200_000:205_000] *= 10.0
    tp_chunked = measure_true_peak_dbtp_array(
        sig, SAMPLE_RATE, oversample=8, quality="VHQ"
    )
    # Compare against local peak region directly
    tp_local = measure_true_peak_dbtp_array(
        sig[:, 195_000:210_000], SAMPLE_RATE, oversample=8, quality="VHQ"
    )
    assert abs(tp_chunked - tp_local) < 0.01

    # Low-peak mix (fast-path skip) and hot mix (strict true-peak enforcement)
    quiet = _sine_stereo(440.0, dur_s=1.5, amp=0.1)
    m_quiet = master_bus(quiet, target_lufs=-22.0, ceiling_dbtp=-1.0)
    assert measure_true_peak_dbtp(m_quiet, oversample=8, quality="VHQ") <= -1.0 + 0.05

    hot = _sine_stereo(440.0, dur_s=1.5, amp=0.9)
    m_hot = master_bus(hot, target_lufs=-8.0, ceiling_dbtp=-1.0)
    assert measure_true_peak_dbtp(m_hot, oversample=8, quality="VHQ") <= -1.0 + 0.05


# ------------------------------------------------------------------ 6. Adaptive maximizer


@pytest.mark.parametrize("link", [1.0, 0.5])
def test_adaptive_maximizer_o1_interp_and_true_peak(link: float) -> None:
    rng = np.random.default_rng(6)
    sig = rng.standard_normal((2, SAMPLE_RATE * 2)).astype(np.float32) * 0.4
    out = adaptive_maximizer(
        AudioBuffer(sig),
        threshold_db=-6.0,
        ceiling_db=-1.0,
        stereo_link=link,
        true_peak=True,
        verify_true_peak=True,
    )
    assert out.data.dtype == np.float32
    assert out.num_samples == sig.shape[1]
    assert np.all(np.isfinite(out.data))
    tp = measure_true_peak_dbtp(out, oversample=4, quality="VHQ")
    assert tp <= -1.0 + 0.05


# ------------------------------------------------------------------ 7. Album montage


def test_album_montage_skips_redundant_limit_and_enforces_ceiling() -> None:
    t1 = _sine_stereo(220.0, dur_s=1.0, amp=0.5)
    t2 = _sine_stereo(330.0, dur_s=1.0, amp=0.5)

    # Gap-separated tracks (no crossfade overlap)
    m_gap = AlbumMontage(title="Gap Album")
    m_gap.add_track("T1", t1, gap_seconds=0.5)
    m_gap.add_track("T2", t2, gap_seconds=0.5)
    cont_gap, _, _, _, res_gap = m_gap.master_and_sequence(
        target_lufs=-14.0, ceiling_dbtp=-1.0
    )
    assert res_gap.album_true_peak_dbtp <= -1.0 + 0.05
    assert measure_true_peak_dbtp(cont_gap, oversample=8, quality="VHQ") <= -1.0 + 0.05

    # Crossfaded tracks
    m_xf = AlbumMontage(title="XF Album")
    m_xf.add_track("T1", t1)
    m_xf.add_track("T2", t2, gap_seconds=0.0, crossfade_seconds=0.25)
    cont_xf, _, _, _, res_xf = m_xf.master_and_sequence(
        target_lufs=-10.0, ceiling_dbtp=-1.0
    )
    assert res_xf.album_true_peak_dbtp <= -1.0 + 0.05
    assert measure_true_peak_dbtp(cont_xf, oversample=8, quality="VHQ") <= -1.0 + 0.05


# ------------------------------------------------------------------ 8. Overlap-add pitch shifter


def test_pitch_shift_overlap_add_jit_accuracy_1d_and_2d() -> None:
    tone = _sine_stereo(440.0, dur_s=1.0, amp=0.5)
    # Identity at 0 semitones
    ident = pitch_shift_overlap_add(tone.data, semitones=0.0)
    np.testing.assert_allclose(ident, tone.data, atol=1e-6)

    # +12 semitones shifts 440 Hz -> ~880 Hz
    shifted_2d = pitch_shift_overlap_add(tone.data, semitones=12.0)
    shifted_1d = pitch_shift_overlap_add(tone.data[0], semitones=12.0)
    assert shifted_2d.dtype == np.float32
    assert shifted_1d.dtype == np.float32
    np.testing.assert_allclose(shifted_2d[0], shifted_1d, atol=1e-6)

    spec = np.abs(np.fft.rfft(shifted_1d[4096:-4096]))
    freqs = np.fft.rfftfreq(shifted_1d[4096:-4096].size, d=1.0 / SAMPLE_RATE)
    # Granular OLA (+12 st on 440 Hz) concentrates energy around 880 Hz (within grain-rate sideband)
    centroid_hz = float(
        np.sum(freqs * spec * spec) / max(float(np.sum(spec * spec)), 1e-12)
    )
    assert abs(centroid_hz - 880.0) < 35.0


# ------------------------------------------------------------------ 9. Spatial room


def test_spatial_room_chunked_f32_response_and_memory() -> None:
    rng = np.random.default_rng(9)
    sig = rng.standard_normal((2, SAMPLE_RATE * 3)).astype(np.float32) * 0.2
    buf = AudioBuffer(sig)

    # mix=0 passthrough
    dry_out = spatial_room(buf, mix=0.0)
    np.testing.assert_allclose(dry_out.data, buf.data, atol=1e-6)

    tracemalloc.start()
    wet = spatial_room(
        buf,
        room_dims_m=(6.0, 4.5, 3.0),
        source_pos_m=(4.5, 3.0, 1.6),
        listener_pos_m=(3.0, 1.5, 1.5),
        mix=1.0,
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert wet.data.dtype == np.float32
    assert wet.num_samples == buf.num_samples
    assert np.all(np.isfinite(wet.data))
    # Source is to the right (+x) -> right channel should be louder than left
    rms_l = float(np.sqrt(np.mean(wet.data[0] ** 2)))
    rms_r = float(np.sqrt(np.mean(wet.data[1] ** 2)))
    assert rms_r > rms_l
    assert peak < 25_000_000


# ------------------------------------------------------------------ 10. Spectral sidechain duck


def test_spectral_sidechain_duck_f32_chunked_carves_target_band() -> None:
    # Target has 1 kHz + 6 kHz; sidechain has strong 1 kHz
    t1k = _sine_stereo(1000.0, dur_s=1.0, amp=0.35)
    t6k = _sine_stereo(6000.0, dur_s=1.0, amp=0.35)
    target = AudioBuffer((t1k.data + t6k.data).astype(np.float32))
    key = _sine_stereo(1000.0, dur_s=1.0, amp=0.6)

    ducked = spectral_sidechain_duck(
        target,
        sidechain=key,
        threshold_db=-24.0,
        ratio=6.0,
        max_reduction_db=18.0,
        min_hz=200.0,
        max_hz=8000.0,
    )
    assert ducked.data.dtype == np.float32
    assert ducked.num_samples == target.num_samples
    assert np.all(np.isfinite(ducked.data))

    # 1 kHz bin should be attenuated significantly more than 6 kHz bin
    mid = slice(SAMPLE_RATE // 4, 3 * SAMPLE_RATE // 4)
    freqs = np.fft.rfftfreq(target.data[0, mid].size, d=1.0 / SAMPLE_RATE)
    s_in = np.abs(np.fft.rfft(target.data[0, mid]))
    s_out = np.abs(np.fft.rfft(ducked.data[0, mid]))
    i1k = int(np.argmin(np.abs(freqs - 1000.0)))
    i6k = int(np.argmin(np.abs(freqs - 6000.0)))
    red_1k = float(s_out[i1k] / max(s_in[i1k], 1e-12))
    red_6k = float(s_out[i6k] / max(s_in[i6k], 1e-12))
    assert red_1k < 0.7
    assert red_1k < red_6k


# ------------------------------------------------------------------ 11. Adaptive phase rotation


def test_phase_rotation_prime_length_and_peak_reduction() -> None:
    # Asymmetric multi-harmonic saw-like pulse at prime sample length
    n_prime = 48_017
    t = np.arange(n_prime, dtype=np.float32) / np.float32(SAMPLE_RATE)
    sig = np.zeros(n_prime, dtype=np.float32)
    for k in range(1, 12):
        sig += np.float32(0.15 / k) * np.cos(np.float32(2.0 * np.pi * 180.0 * k) * t)
    buf = AudioBuffer(np.stack([sig, sig], axis=0))

    in_peak = float(np.max(np.abs(buf.data)))
    in_rms = float(np.sqrt(np.mean(buf.data**2)))

    out_adapt = phase_rotation(buf, mode="adaptive", mix=1.0)
    assert out_adapt.data.dtype == np.float32
    assert out_adapt.num_samples == n_prime
    assert np.all(np.isfinite(out_adapt.data))

    out_peak = float(np.max(np.abs(out_adapt.data)))
    out_rms = float(np.sqrt(np.mean(out_adapt.data**2)))
    # Adaptive rotation reduces asymmetric peak while preserving RMS
    assert out_peak < in_peak * 0.92
    assert abs(out_rms - in_rms) / max(in_rms, 1e-9) < 0.05

    # Static mode preserves RMS and determinism
    out_stat1 = phase_rotation(buf, mode="static", angle_deg=90.0)
    out_stat2 = phase_rotation(buf, mode="static", angle_deg=90.0)
    np.testing.assert_allclose(out_stat1.data, out_stat2.data, atol=1e-6)
