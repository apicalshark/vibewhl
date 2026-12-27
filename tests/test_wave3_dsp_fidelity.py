"""Wave 3 regression tests: Studio Audio Quality & DSP Fidelity (12 tasks)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal.windows import blackmanharris

from vibewhl.assembly.album import AlbumMontage, AlbumTrack
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    adaa1_abs,
    adaa1_asym_tanh,
    adaa1_hard_clip,
    adaa1_sin_fold,
    adaa1_tanh,
    condition_stft_mask,
    istft_stereo_f32,
    loop_with_crossfade,
    oversampled_process,
    resample_mono_bandlimited,
    smooth_stft_gain,
    stft_stereo_f32,
)
from vibewhl.core.export import _opus_compression_level
from vibewhl.core.multichannel import ChannelLayout, MultichannelBuffer
from vibewhl.core.playlist import _eval_clip_envelope, _tile_loop_region
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.ambisonics import (
    convolve_foa_bformat,
    decode_foa_binaural,
    decode_foa_surround,
    encode_foa_ambix,
)
from vibewhl.fx.aquanode_mod_dynamics import ClipPreserve, FETComp
from vibewhl.fx.aquanode_spectral import SpectralCompress, SpectralGate, SpectralLock
from vibewhl.fx.creative_media import bbd_delay, octaver, stompbox_drive
from vibewhl.fx.downspout_dynamics_mix import HelterskelterFX
from vibewhl.fx.master import master_album, measure_true_peak_dbtp
from vibewhl.fx.spectral_dynamics import spectral_sidechain_duck
from vibewhl.fx.swtd_fx_dynamics_drive import DreckschleuderFX, ZahnarztFX
from vibewhl.fx.vocal_dsp import formant_shift
from vibewhl.instruments.aquanode_drums import CoveGrooveSynth, DrumMorpherSynth
from vibewhl.instruments.aquanode_synths import SampleFieldSynth
from vibewhl.instruments.autosampler import AutoSampleConfig, auto_sample
from vibewhl.instruments.downspout_synths import CampioneSynth
from vibewhl.instruments.faust_synths import (
    SYNTH_PRESETS,
    Synth,
    _global_effect_is_linear,
)
from vibewhl.instruments.swtd_drums import CollapseDrumSynth


def _sine_buf(
    freq_hz: float, dur_sec: float = 0.5, amp: float = 0.5, sr: int = SAMPLE_RATE
) -> AudioBuffer:
    n = round(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    wave = (np.sin(2.0 * np.pi * freq_hz * t) * amp).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]), sample_rate=sr)


def _measure_aliasing_dbc(audio: np.ndarray, f0: float, sr: int = SAMPLE_RATE) -> float:
    """Measure peak non-harmonic spurious tone relative to fundamental in dBc."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = x[0]
    n0 = len(x) // 5
    x = x[n0 : len(x) - n0]
    win = blackmanharris(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    df = freqs[1] - freqs[0]
    mask = np.ones(len(freqs), dtype=bool)
    mask[: max(10, int(60.0 / df))] = False
    k = 1
    while k * f0 < sr * 0.495:
        idx = round(k * f0 / df)
        mask[max(0, idx - 12) : min(len(freqs), idx + 13)] = False
        k += 1
    f_idx = round(f0 / df)
    fund = float(np.max(spec[max(0, f_idx - 5) : f_idx + 6]))
    spur = float(np.max(np.where(mask, spec, 0.0)))
    return 20.0 * math.log10(max(spur, 1e-15) / max(fund, 1e-15))


# ---------------------------------------------------------------------------
# Task 1: Zero-padded STFT & temporal mask smoothing
# ---------------------------------------------------------------------------


def test_task1_zero_padded_stft_and_mask_conditioning() -> None:
    buf = _sine_buf(440.0, dur_sec=0.25, amp=0.5)
    spec, _pad_n = stft_stereo_f32(buf.data, n_fft=1024, hop=256, zero_pad=2)
    assert spec.shape[-1] == 1025  # nfft = 2048 -> 1025 bins
    recon = istft_stereo_f32(spec, buf.num_samples, fft=1024, hop=256)
    assert recon.shape == buf.data.shape
    err = float(np.max(np.abs(recon[:, 1024:-1024] - buf.data[:, 1024:-1024])))
    assert err < 1e-4

    # Temporal smoothing reduces step jumps
    step = np.zeros((2, 32, 65), dtype=np.float32)
    step[:, 16:, :] = 1.0
    sm = smooth_stft_gain(step, attack_ms=5.0, release_ms=40.0, hop=256)
    assert sm.shape == step.shape
    assert 0.0 < float(sm[0, 16, 0]) < 1.0

    # Time-limited mask conditioning stays finite and bounded
    mask = np.ones((16, 1025), dtype=np.float32)
    mask[:, 500:] = 0.0
    cond = condition_stft_mask(mask, n_fft=2048)
    assert cond.shape == mask.shape
    assert np.all(np.isfinite(cond))
    assert float(np.min(cond)) >= -0.25 and float(np.max(cond)) <= 1.25

    # Aquanode spectral FX, ZahnarztFX, and formant_shift run cleanly at 2x zero-pad
    for fx in (SpectralCompress(), SpectralGate(), SpectralLock(), ZahnarztFX()):
        out = fx.process(buf)
        assert out.num_samples == buf.num_samples
        assert np.all(np.isfinite(out.data))
    shifted = formant_shift(buf, semitones=3.0)
    assert shifted.num_samples == buf.num_samples
    assert np.all(np.isfinite(shifted.data))


# ---------------------------------------------------------------------------
# Task 2: Album montage true-peak mastering, DDP dither, & energy-weighted loudness
# ---------------------------------------------------------------------------


def test_task2_album_montage_true_peak_and_energy_weighted_loudness(
    tmp_path: Path,
) -> None:
    # Hot tracks with crossfade overlap that would clip > 1.0 without true-peak guard
    t1 = _sine_buf(440.0, dur_sec=0.6, amp=0.95)
    t2 = _sine_buf(440.0, dur_sec=0.6, amp=0.95)
    montage = AlbumMontage(
        tracks=[
            AlbumTrack(
                title="One",
                audio=t1,
                gap_seconds=0.0,
                crossfade_seconds=0.2,
            ),
            AlbumTrack(title="Two", audio=t2, gap_seconds=0.0),
        ]
    )
    continuous, _tracks, _chapters, _cues, res = montage.master_and_sequence(
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
    )
    tp = measure_true_peak_dbtp(continuous)
    assert tp <= -0.85, f"Montage true peak exceeded ceiling: {tp:.2f} dBTP"
    assert res.album_true_peak_dbtp <= -0.85
    montage.export(
        tmp_path / "album",
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        formats=("wav",),
        write_ddp=True,
        dither="tpdf",
        dither_seed=42,
    )
    assert (tmp_path / "album" / "ddp" / "IMAGE.DAT").exists()

    # Energy-weighted loudness in master_album weights longer tracks proportionally
    short_loud = _sine_buf(440.0, dur_sec=0.25, amp=0.8)
    long_quiet = _sine_buf(440.0, dur_sec=2.0, amp=0.1)
    album_res = master_album(
        [short_loud, long_quiet],
        target_lufs=-14.0,
    )
    assert len(album_res.tracks) == 2
    assert math.isfinite(album_res.album_lufs)
    for b in album_res.tracks:
        assert np.all(np.isfinite(b.data))


# ---------------------------------------------------------------------------
# Task 3: Opus compression_level polarity
# ---------------------------------------------------------------------------


def test_task3_opus_compression_level_polarity() -> None:
    assert _opus_compression_level("best") == pytest.approx(0.0)
    assert _opus_compression_level("slowest") == pytest.approx(0.0)
    assert _opus_compression_level("fastest") == pytest.approx(0.7)
    assert _opus_compression_level("worst") == pytest.approx(0.9)
    # Higher bitrate => lower compression_level (higher quality in libsndfile Opus)
    lvl_high = _opus_compression_level("256k")
    lvl_low = _opus_compression_level("64k")
    assert lvl_high is not None and lvl_low is not None
    assert lvl_high < lvl_low


# ---------------------------------------------------------------------------
# Task 4: Autosampler sample rate, amp_veltrack, & tail fade
# ---------------------------------------------------------------------------


def test_task4_autosampler_sample_rate_veltrack_and_tail_fade(tmp_path: Path) -> None:
    synth = Synth("pluck")
    cfg = AutoSampleConfig(
        low_note=60,
        high_note=60,
        note_step=12,
        velocity_layers=(80, 120),
        sample_rate=44100,
        note_duration_s=0.25,
        tail_s=0.15,
        tail_fade_ms=15.0,
        normalize_peak_db=None,
        name="test_pluck",
    )
    res = auto_sample(synth, tmp_path / "kit", config=cfg)
    assert res.sfz_path.exists()
    sfz_text = res.sfz_path.read_text(encoding="utf-8")
    assert "amp_veltrack=0" in sfz_text
    # Check written WAV sample rate is 44100 and tail reaches ~0 smoothly
    wav_files = sorted((tmp_path / "kit" / "samples").glob("*.wav"))
    assert len(wav_files) == 2
    data, sr = sf.read(wav_files[0])
    assert sr == 44100
    assert float(np.max(np.abs(data[-4:]))) < 1e-2

    # Normalized mode defaults to amp_veltrack=100
    cfg_norm = AutoSampleConfig(
        low_note=60,
        high_note=60,
        note_step=12,
        velocity_layers=(100,),
        sample_rate=48000,
        note_duration_s=0.25,
        tail_s=0.15,
        normalize_peak_db=-3.0,
        name="test_pluck_norm",
    )
    res_norm = auto_sample(synth, tmp_path / "kit_norm", config=cfg_norm)
    assert "amp_veltrack=100" in res_norm.sfz_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Task 5: Playlist loop tiling period & clip envelope wrap smoothing
# ---------------------------------------------------------------------------


def test_task5_playlist_loop_period_and_envelope_wrap() -> None:
    # Build a 1000-sample loop with a clear spike at index 0 and post-handle
    src_len = 1000
    full_len = 1200
    src = np.zeros((2, full_len), dtype=np.float32)
    src[:, 0] = 1.0
    src[:, src_len] = 1.0  # post-handle aligns with loop start
    tiled = _tile_loop_region(
        AudioBuffer(src[:, :src_len]),
        target_samples=5000,
        loop_crossfade_ms=2.0,
        post_handle=src[:, src_len:],
    )
    # Spikes must land at exact multiples of 1000 (zero period drift)
    for k in range(5):
        assert float(tiled.data[0, k * src_len]) > 0.7

    # Clip envelope wrap smoothing eliminates step discontinuity at wrap boundary
    tl = Timeline(bpm=120.0)
    lane = AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=0.2),
            AutomationPoint(beat=1.0, value=1.0),
        ],
    )
    cycle = round(0.5 * SAMPLE_RATE)  # 1 beat at 120 BPM
    env = _eval_clip_envelope(
        lane,
        tl,
        total_samples=2 * cycle,
        loop_cycle_samples=cycle,
        loop_crossfade_ms=5.0,
    )
    jump = abs(float(env[cycle] - env[cycle - 1]))
    assert jump < 0.05


# ---------------------------------------------------------------------------
# Task 6: Bandlimited resampling & crossfaded looping
# ---------------------------------------------------------------------------


def test_task6_bandlimited_resampling_and_loop_with_crossfade() -> None:
    mono = np.sin(2.0 * np.pi * 440.0 * np.arange(4096) / SAMPLE_RATE).astype(
        np.float32
    )
    looped = loop_with_crossfade(mono, 12000, crossfade_samples=128)
    assert looped.shape == (12000,)
    assert np.all(np.isfinite(looped))

    resampled = resample_mono_bandlimited(mono, 2.0)
    assert abs(resampled.shape[0] - 2048) <= 4
    assert np.all(np.isfinite(resampled))

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    c_buf = CampioneSynth().render(notes, timeline=tl, duration_seconds=0.6)
    s_buf = SampleFieldSynth().render(notes, timeline=tl, duration_seconds=0.6)
    assert np.all(np.isfinite(c_buf.data)) and float(np.max(np.abs(c_buf.data))) > 0.01
    assert np.all(np.isfinite(s_buf.data)) and float(np.max(np.abs(s_buf.data))) > 0.01


# ---------------------------------------------------------------------------
# Task 7: Faust shared master bus, DC blockers, & Acid 303 keyboard tracking
# ---------------------------------------------------------------------------


def test_task7_faust_master_bus_dc_blockers_and_acid303_tracking() -> None:
    for name, dsp in SYNTH_PRESETS.items():
        assert "effect = _master_bus;" in dsp, f"{name} missing shared _master_bus"
        assert not _global_effect_is_linear(dsp), f"{name} misclassified as linear"

    tl = Timeline(bpm=120.0)

    def _centroid(buf: AudioBuffer) -> float:
        x = buf.data[0].astype(np.float64)
        mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1.0 / buf.sample_rate)
        return float(np.sum(freqs * mag) / max(np.sum(mag), 1e-12))

    a2 = Synth("acid_303", params={"cutoff": 0.22, "envmod": 0.0}).render(
        [NoteEvent(pitch=45, start_beat=0.0, duration_beats=0.8, velocity=100)],
        timeline=tl,
        duration_seconds=0.45,
    )
    c5 = Synth("acid_303", params={"cutoff": 0.22, "envmod": 0.0}).render(
        [NoteEvent(pitch=72, start_beat=0.0, duration_beats=0.8, velocity=100)],
        timeline=tl,
        duration_seconds=0.45,
    )
    assert _centroid(c5) > _centroid(a2) * 1.5

    # Per-voice + bus DC blockers keep steady DC near zero
    for pname in ("chiptune", "saw_lead", "formant_saw_lead", "grit_saw_bass"):
        b = Synth(pname).render(
            [NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=110)],
            timeline=tl,
            duration_seconds=0.6,
        )
        dc = float(np.abs(np.mean(b.data[:, 4800:24000])))
        assert dc < 0.005, f"{pname} steady DC offset too high: {dc}"


# ---------------------------------------------------------------------------
# Task 8: FOA binaural/surround decoding & B-format RIR convolution
# ---------------------------------------------------------------------------


def test_task8_foa_binaural_surround_allrad_and_bformat_rir() -> None:
    src = _sine_buf(500.0, dur_sec=0.3, amp=0.4)
    foa_left = encode_foa_ambix(src, azimuth_deg=-60.0, elevation_deg=0.0)
    bin_out = decode_foa_binaural(foa_left)
    assert bin_out.num_samples == src.num_samples
    rms_l = float(np.sqrt(np.mean(bin_out.data[0] ** 2)))
    rms_r = float(np.sqrt(np.mean(bin_out.data[1] ** 2)))
    assert rms_l > rms_r

    # Surround 5.1 with complementary LR4 high-pass on mains attenuates 40 Hz in mains
    sub_src = _sine_buf(40.0, dur_sec=0.5, amp=0.5)
    foa_sub = encode_foa_ambix(sub_src, azimuth_deg=0.0, elevation_deg=0.0)
    sur_hp = decode_foa_surround(
        foa_sub, layout=ChannelLayout.SURROUND_5_1, highpass_mains=True
    )
    sur_no_hp = decode_foa_surround(
        foa_sub, layout=ChannelLayout.SURROUND_5_1, highpass_mains=False
    )
    # Channel 2 is Center, Channel 3 is LFE
    assert float(np.sqrt(np.mean(sur_hp.data[2, 4800:] ** 2))) < 0.5 * float(
        np.sqrt(np.mean(sur_no_hp.data[2, 4800:] ** 2))
    )
    assert float(np.sqrt(np.mean(sur_hp.data[3, 4800:] ** 2))) > 0.1

    # B-format RIR convolution default mode excites all 4 IR channels from W
    ir = np.zeros((4, 32), dtype=np.float32)
    ir[:, 0] = 1.0
    ir_buf = MultichannelBuffer(ir, layout=ChannelLayout.FOA_AMBIX)
    conv_rir = convolve_foa_bformat(foa_left, ir_buf)
    for ch in range(4):
        assert np.allclose(
            conv_rir.data[ch, : src.num_samples], foa_left.data[0], atol=1e-4
        )
    conv_diag = convolve_foa_bformat(foa_left, ir_buf, mode="diagonal")
    assert np.allclose(conv_diag.data[:, : src.num_samples], foa_left.data, atol=1e-4)


# ---------------------------------------------------------------------------
# Task 9: Layer 1 ADAA1 nonlinear primitives & anti-aliased dynamics/drive
# ---------------------------------------------------------------------------


def test_task9_adaa1_primitives_and_aliasing_suppression() -> None:
    x = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
    for fn in (adaa1_hard_clip, adaa1_tanh, adaa1_asym_tanh, adaa1_sin_fold, adaa1_abs):
        y = fn(x)
        assert y.shape == x.shape
        assert np.all(np.isfinite(y))

    # Stateful chunk continuity in oversampled_process
    buf = _sine_buf(3127.0, dur_sec=1.0, amp=0.7)
    y_full = oversampled_process(
        buf.data,
        lambda s, st: adaa1_tanh(s * 2.0, axis=0, x_prev=st, return_state=True),
        oversample=4,
        frames_first=True,
        chunk_size=100000,
        stateful=True,
    )
    y_chunked = oversampled_process(
        buf.data,
        lambda s, st: adaa1_tanh(s * 2.0, axis=0, x_prev=st, return_state=True),
        oversample=4,
        frames_first=True,
        chunk_size=4096,
        stateful=True,
    )
    assert np.allclose(y_full, y_chunked, atol=1e-4)

    # Aliasing <= -70 dBc across ADAA1-upgraded FX
    assert (
        _measure_aliasing_dbc(
            ClipPreserve(threshold_db=-6.0, knee=0.0, drive_db=8.0).process(buf).data,
            3127.0,
        )
        <= -70.0
    )
    assert (
        _measure_aliasing_dbc(
            FETComp(attack_ms=10.0, oversample=4).process(buf).data,
            3127.0,
        )
        <= -70.0
    )
    assert (
        _measure_aliasing_dbc(
            DreckschleuderFX(drive=0.7, drive_type="scream", chaos=0.0, age=0.0)
            .process(buf)
            .data,
            3127.0,
        )
        <= -70.0
    )
    assert (
        _measure_aliasing_dbc(
            HelterskelterFX(drive=4.0, chaos=0.55).process(buf).data,
            3127.0,
        )
        <= -70.0
    )


# ---------------------------------------------------------------------------
# Task 10: Perceptual-band minimum-phase spectral sidechain ducking
# ---------------------------------------------------------------------------


def test_task10_spectral_sidechain_duck_minimum_phase_and_broadband() -> None:
    n = SAMPLE_RATE
    # Impulse pre-echo < -60 dB
    imp = np.zeros((2, n), dtype=np.float32)
    imp[:, n // 2] = 1.0
    sc_tone = _sine_buf(1000.0, dur_sec=1.0, amp=0.5)
    out_imp = spectral_sidechain_duck(
        AudioBuffer(imp),
        sidechain=sc_tone,
        threshold_db=-24.0,
        ratio=8.0,
        min_hz=200.0,
        max_hz=4000.0,
    )
    pre_peak = float(np.max(np.abs(out_imp.data[0, : n // 2])))
    main_peak = float(np.max(np.abs(out_imp.data[0, n // 2 :])))
    pre_echo_db = 20.0 * math.log10(max(pre_peak, 1e-12) / max(main_peak, 1e-12))
    assert pre_echo_db < -60.0

    # Broadband noise ducks measurably at default -24 dB threshold
    rng = np.random.default_rng(7)
    noise = AudioBuffer((rng.standard_normal((2, n)) * 0.25).astype(np.float32))
    ducked = spectral_sidechain_duck(
        noise, sidechain=noise, threshold_db=-24.0, ratio=4.0
    )
    rms_in = float(np.sqrt(np.mean(noise.data**2)))
    rms_out = float(np.sqrt(np.mean(ducked.data**2)))
    assert rms_out < rms_in * 0.92


# ---------------------------------------------------------------------------
# Task 11: Drum synth onset micro-ramps & truncated-hit tail fade-outs
# ---------------------------------------------------------------------------


def test_task11_drum_synth_onset_and_tail_ramps() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110),
        NoteEvent(pitch=36, start_beat=0.25, duration_beats=0.25, velocity=110),
    ]
    for drum in (CollapseDrumSynth(), DrumMorpherSynth(), CoveGrooveSynth()):
        buf = drum.render(notes, timeline=tl, duration_seconds=0.35)
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 0.01
        # Onset micro-ramp starts at 0 and buffer end fades smoothly to ~0
        assert float(np.max(np.abs(buf.data[:, 0]))) < 0.05
        assert float(np.max(np.abs(buf.data[:, -1]))) < 0.05


# ---------------------------------------------------------------------------
# Task 12: Anti-aliased stompbox drive, PolyBLEP octaver, & BBD delay saturation
# ---------------------------------------------------------------------------


def test_task12_stompbox_octaver_bbd_aliasing() -> None:
    buf = _sine_buf(3127.0, dur_sec=1.0, amp=0.7)
    for model in ("overdrive", "distortion", "fuzz"):
        dbc = _measure_aliasing_dbc(
            stompbox_drive(buf, drive=0.7, model=model).data,  # type: ignore[arg-type]
            3127.0,
        )
        assert dbc <= -70.0, f"stompbox_drive({model}) aliasing={dbc:.1f} dBc"

    assert (
        _measure_aliasing_dbc(
            octaver(
                buf, sub1_level=0.0, sub2_level=0.0, up1_level=1.0, dry_level=0.0
            ).data,
            3127.0 * 2.0,
        )
        <= -70.0
    )
    assert (
        _measure_aliasing_dbc(
            octaver(
                buf,
                sub1_level=1.0,
                sub2_level=0.0,
                up1_level=0.0,
                dry_level=0.0,
                tone_hz=4000.0,
            ).data,
            3127.0 / 2.0,
        )
        <= -70.0
    )
    assert (
        _measure_aliasing_dbc(
            bbd_delay(buf, delay_ms=40.0, feedback=0.5, mod_depth_ms=0.0, mix=1.0).data,
            3127.0,
        )
        <= -70.0
    )
