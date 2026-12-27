"""Wave 5 (System Performance, loop TWki0ItNKvY) regression & parity tests."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

# ---------------------------------------------------------------------------
# Task 1 (003fce83) & Task 12 (bd5c9e01): Modular patch session, RandomSweep,
# JIT _FeedbackStabilizer, & chunked Voronoi PitchQuantizer
# ---------------------------------------------------------------------------


def test_task1_random_sweep_incremental_knot_cache() -> None:
    from vibewhl.core.aquanode_modular import RandomSweep

    sweep = RandomSweep(rate_hz=4.0, seed=123, smoothness=0.6)
    short = sweep.generate(8000)
    longer = sweep.generate(24000)
    assert short.dtype == np.float32
    assert longer.dtype == np.float32
    np.testing.assert_allclose(short, longer[:8000], atol=1e-6)


def test_task1_feedback_stabilizer_jit_parity() -> None:
    from vibewhl.core.aquanode_modular import _FeedbackStabilizer

    rng = np.random.default_rng(7)
    x1d = (rng.standard_normal(4096) * 0.8 + 0.25).astype(np.float32)
    x2d = np.stack([x1d, -0.5 * x1d + 0.1], axis=0).astype(np.float32)

    r_val = 0.995
    ceil = 0.95
    stab = _FeedbackStabilizer(r=r_val, ceiling=ceil)
    y1d = stab.process(x1d)
    y2d = stab.process(x2d)
    assert y1d.dtype == np.float32 and y1d.shape == x1d.shape
    assert y2d.dtype == np.float32 and y2d.shape == x2d.shape
    assert np.all(np.isfinite(y1d)) and np.all(np.isfinite(y2d))
    assert float(np.max(np.abs(y1d))) <= ceil + 1e-6
    assert float(np.max(np.abs(y2d))) <= ceil + 1e-6

    # Exact reference 1-pole DC blocker + tanh ceiling
    ref = np.empty(x1d.shape[0], dtype=np.float32)
    prev_x = 0.0
    prev_y = 0.0
    for i in range(x1d.shape[0]):
        xi = float(x1d[i])
        yi = xi - prev_x + r_val * prev_y
        prev_x = xi
        prev_y = yi
        ref[i] = np.float32(ceil * math.tanh(yi / ceil))
    np.testing.assert_allclose(y1d, ref, atol=1e-5)


def test_task1_modular_patch_per_render_session() -> None:
    from vibewhl.core.aquanode_modular import AquanodeModularPatch, RandomSweep

    patch = AquanodeModularPatch(name="wave5_test", block_size=512)
    patch.add_cv_block("mod", RandomSweep(rate_hz=2.0, seed=11))
    patch.add_node(
        "gain",
        lambda inputs, block_size, _pos, _sr, params: (
            np.tile(
                np.asarray(inputs.get("gain", params["gain"]), dtype=np.float32), (2, 1)
            )
            if isinstance(inputs.get("gain"), np.ndarray)
            else np.full((2, block_size), float(params["gain"]), dtype=np.float32)
        ),
        params={"gain": 0.5},
        signal_kind="audio",
    )
    patch.connect("mod", "gain", dst_port="gain", signal_kind="cv", gain=0.25)
    patch.output_node = "gain"

    out = patch.process(4096)
    audio = out["gain"]
    assert audio.dtype == np.float32
    assert audio.shape == (2, 4096)
    assert np.all(np.isfinite(audio))


def test_task12_pitch_quantizer_chunked_voronoi_parity() -> None:
    from vibewhl.core.aquanode_modular import PitchQuantizer

    pq = PitchQuantizer(root=0, scale="pentatonic_minor", volts_per_octave=False)
    assert hasattr(pq, "_candidates") and hasattr(pq, "_midpoints")

    # Exercise > 65,536 samples including exact midpoint boundary cases
    rng = np.random.default_rng(42)
    cv = rng.uniform(-36.0, 36.0, size=70_000).astype(np.float64)
    # Inject exact Voronoi midpoints to verify left-side tie breaking
    for idx_m, mid in enumerate(pq._midpoints[: min(5, len(pq._midpoints))]):
        cv[idx_m] = float(mid)

    got = pq.process(cv)
    assert got.dtype == np.float32
    assert got.shape == cv.shape

    # Reference brute-force argmin matching original semantics
    octs = np.floor(cv / 12.0) * 12.0
    rem = cv - octs
    dists = np.abs(rem[:, None] - pq._candidates[None, :])
    nearest = pq._candidates[np.argmin(dists, axis=1)]
    expected = (octs + nearest).astype(np.float32)
    np.testing.assert_allclose(got, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Task 2 (22c6e3a1): Thread-safe JIT sidechain_duck & worker-thread routing
# ---------------------------------------------------------------------------


def test_task2_sidechain_duck_jit_thread_safe_and_worker_classified() -> None:
    from vibewhl.assembly._session_mix_waves import _FAUST_FX_MODULES
    from vibewhl.core.dsp import sidechain_duck_stereo
    from vibewhl.core.faust_util import _FAUST_OBJECT_MODULES
    from vibewhl.fx._descriptors import _REQUIRES_MAIN_THREAD_STAGES
    from vibewhl.fx.routing import sidechain_duck

    assert "vibewhl.fx.routing" not in _FAUST_OBJECT_MODULES
    assert "vibewhl.fx.routing" not in _FAUST_FX_MODULES
    assert "sidechain_duck" not in _REQUIRES_MAIN_THREAD_STAGES

    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    pad = np.stack([0.5 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0)
    trig = np.zeros((2, n), dtype=np.float32)
    trig[:, 4800:12000] = 0.9

    ducked_arr = sidechain_duck_stereo(
        pad, trig, threshold_db=-24.0, ratio=8.0, attack_ms=2.0, release_ms=80.0
    )
    assert ducked_arr.dtype == np.float32
    assert ducked_arr.shape == pad.shape
    # Audio during trigger must be significantly attenuated compared to pre-trigger
    rms_pre = float(np.sqrt(np.mean(ducked_arr[:, :4000] ** 2)))
    rms_during = float(np.sqrt(np.mean(ducked_arr[:, 6000:11000] ** 2)))
    assert rms_during < rms_pre * 0.4

    # Thread-safety: concurrent calls produce identical bit-exact results
    buf_pad = AudioBuffer(pad, sample_rate=SAMPLE_RATE)
    buf_trig = AudioBuffer(trig, sample_rate=SAMPLE_RATE)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: (
                    sidechain_duck(
                        buf_pad, buf_trig, threshold_db=-24.0, ratio=8.0
                    ).data
                ),
                range(4),
            )
        )
    for res in results[1:]:
        np.testing.assert_array_equal(res, results[0])


# ---------------------------------------------------------------------------
# Task 3 (489e36a3): Precombined FOA binaural filter bank (preserving Wave 3)
# ---------------------------------------------------------------------------


def test_task3_foa_binaural_filter_bank_preserves_wave3_sn3d_and_caches() -> None:
    from vibewhl.fx.ambisonics import (
        _get_foa_binaural_filter_bank,
        _octahedral_foa_decode_matrix,
        decode_foa_binaural,
        encode_foa_ambix,
    )

    mat = _octahedral_foa_decode_matrix()
    assert mat.shape == (6, 4)
    # Wave 3 3D SN3D dipole factor = 3.0 * (1/sqrt(3)) = sqrt(3) on +Y speaker (row 2, col 1)
    # divided by 6 speakers => sqrt(3) / 6
    expected_y = math.sqrt(3.0) / 6.0
    assert abs(float(mat[2, 1]) - expected_y) < 1e-6

    bank1 = _get_foa_binaural_filter_bank(None)
    bank2 = _get_foa_binaural_filter_bank(None)
    assert bank1 is bank2  # LRU cache hit
    assert bank1.dtype == np.float32
    assert bank1.shape[0] == 4 and bank1.shape[1] == 2
    assert not bank1.flags.writeable

    # Verify lateralization: -90 deg (left) must be louder in L than R (clockwise-positive)
    t = np.arange(SAMPLE_RATE // 4, dtype=np.float32) / float(SAMPLE_RATE)
    sig = AudioBuffer(
        np.stack([0.4 * np.sin(2.0 * np.pi * 600.0 * t)] * 2, axis=0),
        sample_rate=SAMPLE_RATE,
    )
    foa_left = encode_foa_ambix(sig, azimuth_deg=-90.0, elevation_deg=0.0)
    bin_left = decode_foa_binaural(foa_left)
    assert bin_left.data.dtype == np.float32
    assert bin_left.num_samples == sig.num_samples
    rms_l = float(np.sqrt(np.mean(bin_left.data[0] ** 2)))
    rms_r = float(np.sqrt(np.mean(bin_left.data[1] ** 2)))
    assert rms_l > rms_r * 1.15


# ---------------------------------------------------------------------------
# Task 4 (525eb4f8): Streaming sequence LUFS, master_album, AlbumMontage.export
# ---------------------------------------------------------------------------


def test_task4_streaming_sequence_lufs_and_montage_export(tmp_path: Path) -> None:
    from vibewhl.assembly.album import AlbumMontage, AlbumTrack
    from vibewhl.core._loudness import (
        measure_integrated_lufs_array,
        measure_integrated_lufs_sequence,
    )
    from vibewhl.fx.master import master_album

    t = np.arange(SAMPLE_RATE, dtype=np.float32) / float(SAMPLE_RATE)
    a1 = np.stack([0.25 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0)
    a2 = np.stack([0.15 * np.sin(2.0 * np.pi * 330.0 * t)] * 2, axis=0)
    gap = np.zeros((2, SAMPLE_RATE // 4), dtype=np.float32)

    seq_lufs = measure_integrated_lufs_sequence([a1, gap, a2], SAMPLE_RATE)
    cat_lufs = measure_integrated_lufs_array(
        np.concatenate([a1, gap, a2], axis=1), SAMPLE_RATE
    )
    assert abs(seq_lufs - cat_lufs) < 0.05

    b1 = AudioBuffer(a1, sample_rate=SAMPLE_RATE)
    b2 = AudioBuffer(a2, sample_rate=SAMPLE_RATE)
    result = master_album(
        [b1, b2],
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
    )
    assert len(result.tracks) == 2
    assert all(tp <= -0.95 for tp in result.track_true_peaks_dbtp)

    montage = AlbumMontage(
        title="Wave 5 Album",
        tracks=[
            AlbumTrack(title="One", audio=result.tracks[0], gap_seconds=0.25),
            AlbumTrack(title="Two", audio=result.tracks[1], gap_seconds=0.0),
        ],
    )
    out = montage.export(
        tmp_path,
        formats=("wav", "flac"),
        write_cue=True,
        write_ddp=False,
    )
    assert out.album_true_peak_dbtp <= -0.95
    assert list(tmp_path.glob("*.wav"))
    assert list(tmp_path.glob("*.flac"))
    assert list(tmp_path.glob("*.cue"))


# ---------------------------------------------------------------------------
# Task 5 (6a68efb4): O(R) rolling-row JIT Sakoe-Chiba banded DTW
# ---------------------------------------------------------------------------


def test_task5_rolling_row_jit_dtw_exact_parity() -> None:
    from vibewhl.core.alignment import _sakoe_chiba_banded_dtw

    rng = np.random.default_rng(99)
    n_g, n_t, dim = 72, 64, 12
    guide = rng.standard_normal((n_g, dim))
    target = rng.standard_normal((n_t, dim))
    radius = 12

    g_idx, t_idx, cost = _sakoe_chiba_banded_dtw(guide, target, radius)
    got_path = list(zip(t_idx.tolist(), g_idx.tolist(), strict=True))

    # Dense reference DP with identical Euclidean distance & tie-breaking (0 diag, 1 up, 2 left)
    dp = np.full((n_t, n_g), np.inf, dtype=np.float64)
    ptr = np.full((n_t, n_g), -1, dtype=np.int8)
    for i in range(n_t):
        center_j = round(i * (n_g - 1) / max(1, n_t - 1))
        j_lo = max(0, center_j - radius)
        j_hi = min(n_g - 1, center_j + radius)
        for j in range(j_lo, j_hi + 1):
            d = float(np.linalg.norm(guide[j] - target[i]))
            if i == 0 and j == 0:
                dp[0, 0] = d
                ptr[0, 0] = 0
                continue
            best = math.inf
            best_dir = -1
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]
                best_dir = 0
            if i > 0 and dp[i - 1, j] < best:
                best = dp[i - 1, j]
                best_dir = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]
                best_dir = 2
            if best_dir != -1:
                dp[i, j] = d + best
                ptr[i, j] = best_dir
    ref_path: list[tuple[int, int]] = []
    ci, cj = n_t - 1, n_g - 1
    while True:
        ref_path.append((ci, cj))
        if ci == 0 and cj == 0:
            break
        p = int(ptr[ci, cj])
        if p == 0:
            ci -= 1
            cj -= 1
        elif p == 1:
            ci -= 1
        else:
            cj -= 1
    ref_path.reverse()

    assert got_path == ref_path
    assert abs(cost - float(dp[n_t - 1, n_g - 1]) / float(len(ref_path))) < 1e-9


# ---------------------------------------------------------------------------
# Task 6 (6d5e8c87): Chunked frames_first oversampling & _tape_saturate
# ---------------------------------------------------------------------------


def test_task6_oversampled_saturate_chunked_and_tape_saturate() -> None:
    from vibewhl.core.dsp import adaa1_tanh, oversampled_saturate
    from vibewhl.instruments.swtd_physical import _tape_saturate

    n = 72_000
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    stereo = np.stack(
        [0.8 * np.sin(2.0 * np.pi * 220.0 * t), 0.7 * np.cos(2.0 * np.pi * 330.0 * t)],
        axis=0,
    ).astype(np.float32)

    y_chunked = oversampled_saturate(
        stereo, lambda x: np.tanh(x * np.float32(2.0)), oversample=4
    )
    y_full = oversampled_saturate(
        stereo,
        lambda x: np.tanh(x * np.float32(2.0)),
        oversample=4,
        chunk_size=None,
    )
    assert y_chunked.dtype == np.float32
    np.testing.assert_allclose(y_chunked, y_full, atol=1e-4)

    # Opt-out frames_first=False supports axis=-1 callbacks like adaa1_tanh
    y_ch_first = oversampled_saturate(
        stereo[:, :4096],
        lambda up: adaa1_tanh(up * np.float32(1.5), axis=-1),
        oversample=4,
        frames_first=False,
    )
    assert y_ch_first.dtype == np.float32 and y_ch_first.shape == (2, 4096)

    taped = _tape_saturate(stereo, drive=0.6, wobble=0.4)
    assert taped.dtype == np.float32 and taped.shape == stereo.shape
    assert np.all(np.isfinite(taped))


# ---------------------------------------------------------------------------
# Task 7 (8244a865): Native float32 zero-padded STFT & cepstral spectral FX
# ---------------------------------------------------------------------------


def test_task7_stft_stereo_zp_and_cepstral_lifter_and_fx() -> None:
    import vibewhl.core as vcore
    from vibewhl.fx.aquanode_filters_eq import AutoMorphEQ
    from vibewhl.fx.aquanode_spectral import CepstralMorph
    from vibewhl.fx.downspout_filters_spectral import QuefrencyFX, SinevoxFX

    assert hasattr(vcore, "stft_stereo_zp_f32")
    assert hasattr(vcore, "istft_stereo_zp_f32")
    assert hasattr(vcore, "cepstral_lifter_f32")

    n = 16384
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    stereo = np.stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 660.0 * t)],
        axis=0,
    ).astype(np.float32)

    spec, win_len, hop_eff = vcore.stft_stereo_zp_f32(stereo, n_fft=1024, hop=256)
    assert win_len == 1024
    assert hop_eff == 256
    assert spec.shape[0] == 2 and spec.shape[2] == 1025
    assert spec.dtype == np.complex64
    recon = vcore.istft_stereo_zp_f32(spec, n, win_len=win_len, hop_len=hop_eff)
    assert recon.dtype == np.float32 and recon.shape == stereo.shape
    np.testing.assert_allclose(recon[:, 1024:-1024], stereo[:, 1024:-1024], atol=2e-4)

    log_mag = np.log(np.maximum(np.abs(spec[0]), np.float32(1e-7)))
    lifter = np.zeros(2048, dtype=np.float32)
    lifter[0] = 1.0
    lifter[1:24] = 2.0
    env = vcore.cepstral_lifter_f32(log_mag, lifter, n=2048)
    assert env.dtype == np.float32 and env.shape == log_mag.shape
    assert np.all(np.isfinite(env))

    buf = AudioBuffer(stereo, sample_rate=SAMPLE_RATE)
    for fx in (
        SinevoxFX(mix=0.5),
        QuefrencyFX(mix=0.5),
        CepstralMorph(mix=0.5),
        AutoMorphEQ(mix=0.5),
    ):
        res = fx.process(buf)
        assert res.data.dtype == np.float32
        assert res.data.shape == buf.data.shape
        assert np.all(np.isfinite(res.data))


# ---------------------------------------------------------------------------
# Task 8 (a16f6e89): SWTD dynamics _env_follow_ar delegation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 15, 16, 17, 1024, 1031])
def test_task8_swtd_env_follow_ar_matches_reference(n: int) -> None:
    from vibewhl.fx.swtd_fx_dynamics_drive import _env_follow_ar

    rng = np.random.default_rng(100 + n)
    x = rng.standard_normal(n).astype(np.float32)
    got = _env_follow_ar(x, attack_ms=5.0, release_ms=60.0, sr=SAMPLE_RATE)
    assert got.dtype == np.float32 and got.shape == (n,)
    if n == 0:
        return

    hop = 16
    nb = (n + hop - 1) // hop
    pad = nb * hop - n
    a = np.abs(x)
    if pad > 0:
        a = np.concatenate([a, np.zeros(pad, dtype=a.dtype)])
    blk = a.reshape(nb, hop).max(axis=1).astype(np.float64)
    dt = float(hop) / float(SAMPLE_RATE)
    ka = math.exp(-dt / 0.005)
    kr = math.exp(-dt / 0.060)
    ref = np.empty(nb, dtype=np.float64)
    cur = 0.0
    for i in range(nb):
        v = float(blk[i])
        k = ka if v > cur else kr
        cur = v + k * (cur - v)
        ref[i] = cur
    expected = np.repeat(ref, hop)[:n].astype(np.float32)
    np.testing.assert_allclose(got, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Task 9 (1b9949c8): Weighted polyblep_square_bank_os & JIT saw/pulse
# ---------------------------------------------------------------------------


def test_task9_polyblep_weighted_bank_and_jit_oscillators() -> None:
    from vibewhl.core.dsp import (
        polyblep_pulse_os,
        polyblep_saw_os,
        polyblep_square_bank_os,
        polyblep_square_os,
    )

    n = 4096
    freqs = (310.0, 520.0)
    weights = (1.0, 0.7)
    bank = polyblep_square_bank_os(
        freqs, n, weights=weights, sample_rate=SAMPLE_RATE, oversample=2
    )
    ref = weights[0] * polyblep_square_os(
        freqs[0], n, sample_rate=SAMPLE_RATE, oversample=2
    ) + weights[1] * polyblep_square_os(
        freqs[1], n, sample_rate=SAMPLE_RATE, oversample=2
    )
    np.testing.assert_allclose(bank, ref, atol=1e-5)

    # Scalar & array frequency saw and pulse
    f_arr = np.linspace(110.0, 440.0, n, dtype=np.float64)
    saw_s = polyblep_saw_os(220.0, n, sample_rate=SAMPLE_RATE, oversample=2)
    saw_a = polyblep_saw_os(f_arr, n, sample_rate=SAMPLE_RATE, oversample=2)
    pls_s = polyblep_pulse_os(
        220.0, n, duty=0.35, sample_rate=SAMPLE_RATE, oversample=2
    )
    pls_a = polyblep_pulse_os(
        f_arr, n, duty=0.35, sample_rate=SAMPLE_RATE, oversample=2
    )
    for arr in (saw_s, saw_a, pls_s, pls_a):
        assert arr.shape == (n,)
        assert np.all(np.isfinite(arr))
        assert float(np.max(np.abs(arr))) <= 1.25


# ---------------------------------------------------------------------------
# Task 10 (5c42a2c0): Shared decimated float32 HPSS in transcription & chords
# ---------------------------------------------------------------------------


def test_task10_shared_hpss_and_transcription_and_chords() -> None:
    from vibewhl.core import stems
    from vibewhl.core._hpss import _fast_hpss_f32, hpss_spectrogram_f32
    from vibewhl.core.timeline import Timeline
    from vibewhl.core.transcription import (
        _transcribe_harmony,
        extract_chords_from_audio,
        transcribe_audio,
    )

    # Backward-compatible re-export in core.stems
    assert stems._fast_hpss_f32 is _fast_hpss_f32

    # Spectrogram-domain HPSS separates horizontal harmonic line vs vertical percussive click
    mag = np.full((128, 64), 1e-4, dtype=np.float32)
    mag[30, :] = 1.0  # sustained harmonic bin across time
    mag[:, 32] = 1.0  # broadband percussive impulse at one frame
    s_harm, s_perc = hpss_spectrogram_f32(mag, kernel_size=15)
    assert s_harm.dtype == np.float32 and s_perc.dtype == np.float32
    assert float(s_harm[30, 10]) > float(s_perc[30, 10]) * 3.0
    assert float(s_perc[80, 32]) > float(s_harm[80, 32]) * 3.0

    # End-to-end harmony transcription (direct 48 kHz call) & chord extraction
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    triad = (
        0.25 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.25 * np.sin(2.0 * np.pi * 392.00 * t)
    ).astype(np.float32)
    tl = Timeline(bpm=120.0)
    harm_notes = _transcribe_harmony(triad, tl, sample_rate=SAMPLE_RATE)
    assert len(harm_notes) > 0

    buf = AudioBuffer(np.stack([triad, triad], axis=0), sample_rate=SAMPLE_RATE)
    res_h = transcribe_audio(buf, mode="harmony", bpm=120.0)
    assert len(res_h.pattern.notes) > 0

    chords = extract_chords_from_audio(buf, bpm=120.0)
    assert len(chords.blocks) > 0


# ---------------------------------------------------------------------------
# Task 11 (96759b78): Chunked float32 chorus, room, & delay in synths
# ---------------------------------------------------------------------------


def test_task11_chunked_float32_chorus_room_and_delay() -> None:
    from vibewhl.instruments.aquanode_synths import _apply_stereo_chorus
    from vibewhl.instruments.swtd_physical import _church_room
    from vibewhl.instruments.swtd_synths_analog import _stereo_delay

    # Exceed 32,768 chunk size to exercise multi-chunk boundary continuity
    n = 70_000
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    stereo = np.stack(
        [0.4 * np.sin(2.0 * np.pi * 220.0 * t), 0.35 * np.sin(2.0 * np.pi * 330.0 * t)],
        axis=0,
    ).astype(np.float32)

    chorused = _apply_stereo_chorus(stereo, rate_hz=0.7, depth_ms=4.5, mix=0.4)
    roomed = _church_room(stereo, mix=0.35, decay_s=1.4, tone=0.6)
    delayed = _stereo_delay(
        stereo, delay_ms=180.0, feedback=0.4, mix=0.3, ping_pong=True, damping_hz=4800.0
    )

    for out in (chorused, roomed, delayed):
        assert out.dtype == np.float32
        assert out.shape == (2, n)
        assert np.all(np.isfinite(out))

    # Verify _apply_stereo_chorus matches np.interp reference
    idx = np.arange(n, dtype=np.float64)
    base_delay = 0.012 * float(SAMPLE_RATE)
    depth_samp = 4.5 * 0.001 * float(SAMPLE_RATE)
    omega = 2.0 * math.pi * 0.7 / float(SAMPLE_RATE)
    pos_l = np.clip(idx - (base_delay + depth_samp * np.sin(omega * idx)), 0.0, n - 1.0)
    ref_l = (
        (1.0 - 0.5 * 0.4) * stereo[0] + 0.4 * np.interp(pos_l, idx, stereo[0])
    ).astype(np.float32)
    np.testing.assert_allclose(chorused[0], ref_l, atol=2e-5)
