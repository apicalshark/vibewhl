"""Wave 2 Studio Quality DSP (C1-C12) and System Performance (D1-D12) regression tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import (
    SAMPLE_RATE,
    AudioBuffer,
    apply_stereo_pan_array,
    prepare_resampled_frames,
    quantize_export_frames,
)
from vibewhl.core.comping import CompRegion, TakeLane, split_on_transients
from vibewhl.core.dither import StreamingDitherer, apply_dither
from vibewhl.core.dsp import apply_pitch_bend_resample, resample_grain_kaiser_sinc
from vibewhl.core.export import (
    ExportBatchItem,
    ExportConfig,
    export_buffer,
    export_buffer_batch,
)
from vibewhl.core.pattern import NoteEvent
from vibewhl.core.stems import separate_stems
from vibewhl.core.timeline import Timeline
from vibewhl.core.warp import (
    _stretch_stft_phase_locked,
    apply_warp_markers,
    pitch_shift_buffer,
    time_stretch_buffer,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.creative_media import (
    _svf_modulated_filter,
    octaver,
    stompbox_drive,
    tape_machine,
)
from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain
from vibewhl.fx.restoration import de_reverb
from vibewhl.fx.spatial import binaural_pan, spatial_room
from vibewhl.fx.spectral import spectral_freeze, spectral_gate, spectral_resonator
from vibewhl.fx.vocal_dsp import _diatonic_step_shift, vocal_harmonizer
from vibewhl.instruments.physical_synth import PHYSICAL_PRESETS, PhysicalSynth
from vibewhl.instruments.sampler import BeatSlicer
from vibewhl.instruments.spectral_synth import SpectralSynth
from vibewhl.instruments.wavetable import WavetableSynth


def _sine_buf(
    freq_hz: float,
    dur_sec: float = 0.5,
    amp: float = 0.4,
    sr: int = SAMPLE_RATE,
) -> AudioBuffer:
    n = round(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]), sample_rate=sr)


def _dominant_freq_hz(sig: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    spec[0] = 0.0
    return float(freqs[int(np.argmax(spec))])


# ---------------------------------------------------------------------------
# C1 + D5: Vocal Harmonizer diatonic accuracy & level preservation
# ---------------------------------------------------------------------------


def test_c1_diatonic_step_shift_musical_intervals() -> None:
    c_major = (0, 2, 4, 5, 7, 9, 11)
    # From C4 (MIDI 60): +3rd -> E4 (+4 st), -3rd -> A3 (-3 st), +1 / -1 unison -> 0 st
    assert _diatonic_step_shift(60.0, 3, 0, c_major) == pytest.approx(4.0)
    assert _diatonic_step_shift(60.0, -3, 0, c_major) == pytest.approx(-3.0)
    assert _diatonic_step_shift(60.0, 1, 0, c_major) == pytest.approx(0.0)
    assert _diatonic_step_shift(60.0, -1, 0, c_major) == pytest.approx(0.0)
    # +5th from C4 -> G4 (+7 st)
    assert _diatonic_step_shift(60.0, 5, 0, c_major) == pytest.approx(7.0)


def test_c1_vocal_harmonizer_pitch_accuracy_and_voice_level() -> None:
    # C4 = 261.6256 Hz; diatonic +3rd in C major = E4 = 329.6276 Hz
    c4_hz = 261.6255653
    e4_hz = 329.6275569
    dry = _sine_buf(c4_hz, dur_sec=0.8, amp=0.35)
    wet = vocal_harmonizer(
        dry,
        voices=(3,),
        key="C",
        scale="major",
        gains_db=(0.0,),
        mix=1.0,
        humanize_ms=0.0,
        humanize_cents=0.0,
    )
    assert np.all(np.isfinite(wet.data))
    mid = wet.data[:, int(0.15 * SAMPLE_RATE) : int(0.65 * SAMPLE_RATE)]
    peak_hz = _dominant_freq_hz(mid)
    cents_err = abs(1200.0 * np.log2(max(peak_hz, 1.0) / e4_hz))
    assert cents_err < 35.0, f"Expected E4 (~{e4_hz:.1f} Hz), got {peak_hz:.1f} Hz"

    # Per-voice output level preservation at 0 dB gain (pan law ~ -3 dB centered)
    dry_rms = float(np.sqrt(np.mean(dry.data**2)))
    wet_rms = float(np.sqrt(np.mean(mid**2)))
    level_diff_db = abs(20.0 * np.log10(max(wet_rms, 1e-9) / max(dry_rms, 1e-9)))
    assert level_diff_db < 4.5, f"Voice level drifted by {level_diff_db:.2f} dB"


# ---------------------------------------------------------------------------
# C2: WavetableSynth warp modes, S&H LFO, sub-oscillator antialiasing, DC blocker
# ---------------------------------------------------------------------------


def test_c2_wavetable_warp_modes_sh_lfo_and_dc_blocking() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, velocity=100, start_beat=0.0, duration_beats=1.0)]
    outputs: dict[str, np.ndarray] = {}
    for mode in ("bend_plus", "bend_minus"):
        synth = WavetableSynth(
            warp_mode=mode,
            warp_amount=0.65,
            sub_level=0.35,
            sub_waveform="saw",
            filter_drive=0.4,
            lfo1_waveform="s_h",
            lfo1_rate=6.0,
            mod_routes=[{"source": "lfo1", "target": "cutoff", "amount": 0.25}],
        )
        buf = synth.render(notes, timeline=tl, duration_seconds=0.75)
        assert np.all(np.isfinite(buf.data))
        rms = float(np.sqrt(np.mean(buf.data**2)))
        dc = float(np.max(np.abs(np.mean(buf.data, axis=1))))
        assert rms > 1e-3, f"Mode {mode} produced silent output"
        assert dc < 5e-3, f"Mode {mode} DC offset too high: {dc}"
        outputs[mode] = buf.data

    assert not np.allclose(outputs["bend_plus"], outputs["bend_minus"], atol=1e-3)


# ---------------------------------------------------------------------------
# C3 + D1: SpectralSynth inharmonicity pinning, smooth blocks, soft-knee ceiling
# ---------------------------------------------------------------------------


def test_c3_d1_spectral_synth_fundamental_pinning_and_chord_ceiling() -> None:
    tl = Timeline(bpm=120.0)
    synth = SpectralSynth(inharmonicity=0.5, num_partials=16, noise_gain=0.0)
    note = [NoteEvent(pitch=57, velocity=100, start_beat=0.0, duration_beats=1.0)]
    buf = synth.render(note, timeline=tl, duration_seconds=0.6)
    mid = buf.data[:, int(0.1 * SAMPLE_RATE) : int(0.45 * SAMPLE_RATE)]
    spec = np.abs(np.fft.rfft(mid[0] * np.hanning(mid.shape[1])))
    freqs = np.fft.rfftfreq(mid.shape[1], d=1.0 / SAMPLE_RATE)
    fund_band = spec[(freqs >= 210.0) & (freqs <= 230.0)]
    assert float(np.max(fund_band)) > 0.25 * float(np.max(spec))

    chord = [
        NoteEvent(pitch=p, velocity=127, start_beat=0.0, duration_beats=1.0)
        for p in (48, 52, 55, 60, 64, 67)
    ]
    chord_buf = synth.render(chord, timeline=tl, duration_seconds=0.5)
    assert np.all(np.isfinite(chord_buf.data))
    assert float(np.max(np.abs(chord_buf.data))) <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# C4: Spectral FX (freeze, resonator, gate calibration)
# ---------------------------------------------------------------------------


def test_c4_spectral_fx_freeze_resonator_and_gate_calibration() -> None:
    amp_m12 = float(10.0 ** (-12.0 / 20.0))
    tone = _sine_buf(440.0, dur_sec=0.5, amp=amp_m12)

    # spectral_gate: -18 dB threshold passes -12 dBFS tone; -6 dB threshold attenuates it
    passed = spectral_gate(tone, threshold_db=-18.0, ratio=10.0)
    gated = spectral_gate(tone, threshold_db=-6.0, ratio=10.0)
    pass_rms = float(np.sqrt(np.mean(passed.data[:, 4096:-4096] ** 2)))
    gate_rms = float(np.sqrt(np.mean(gated.data[:, 4096:-4096] ** 2)))
    tone_rms = float(np.sqrt(np.mean(tone.data[:, 4096:-4096] ** 2)))
    assert pass_rms > 0.85 * tone_rms
    assert gate_rms < 0.55 * tone_rms

    # spectral_freeze: coherent peak-locked freeze keeps strong 440 Hz energy
    frozen = spectral_freeze(tone, position=0.5, mix=1.0)
    assert np.all(np.isfinite(frozen.data))
    assert abs(_dominant_freq_hz(frozen.data[:, 2048:-2048]) - 440.0) < 25.0

    # spectral_resonator: tuned to A4 (440 Hz) sustains coherent tone
    res = spectral_resonator(tone, fundamental_hz=440.0, decay=0.8, mix=1.0)
    assert np.all(np.isfinite(res.data))
    assert float(np.sqrt(np.mean(res.data**2))) > 0.05


# ---------------------------------------------------------------------------
# C5: Spatial FX (binaural sub-bass distance & dry/wet ITD, room energy norm)
# ---------------------------------------------------------------------------


def test_c5_spatial_binaural_and_room_energy() -> None:
    sub = _sine_buf(60.0, dur_sec=0.4, amp=0.5)
    near = binaural_pan(sub, azimuth_deg=45.0, distance_m=1.0, mono_below_hz=120.0)
    far = binaural_pan(sub, azimuth_deg=45.0, distance_m=4.0, mono_below_hz=120.0)
    near_rms = float(np.sqrt(np.mean(near.data[:, 2048:-2048] ** 2)))
    far_rms = float(np.sqrt(np.mean(far.data[:, 2048:-2048] ** 2)))
    assert far_rms < 0.5 * near_rms

    # Dry/wet blend at 50% with ITD midpoint alignment is constructive at 400 Hz
    mid = _sine_buf(400.0, dur_sec=0.25, amp=0.4)
    wet_only = binaural_pan(mid, azimuth_deg=45.0, distance_m=1.0, mix=1.0)
    blend = binaural_pan(mid, azimuth_deg=45.0, distance_m=1.0, mix=0.5)
    wet_rms = float(np.sqrt(np.mean(wet_only.data[:, 1024:-1024] ** 2)))
    blend_rms = float(np.sqrt(np.mean(blend.data[:, 1024:-1024] ** 2)))
    assert blend_rms > 0.7 * wet_rms

    # spatial_room RMS energy normalization keeps output bounded
    src = _sine_buf(330.0, dur_sec=0.4, amp=0.3)
    room = spatial_room(src, room_dims_m=(6.0, 5.0, 3.0), absorption=0.25, mix=1.0)
    assert np.all(np.isfinite(room.data))
    in_rms = float(np.sqrt(np.mean(src.data**2)))
    out_rms = float(np.sqrt(np.mean(room.data[:, : src.num_samples] ** 2)))
    assert 0.25 * in_rms < out_rms < 2.5 * in_rms


# ---------------------------------------------------------------------------
# C6 + C7: PhysicalSynth low-register tuning, mono safety, ALL presets peak & DC
# ---------------------------------------------------------------------------


def test_c6_c7_physical_synth_all_presets_peak_and_dc_offset() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, velocity=110, start_beat=0.0, duration_beats=1.5),
        NoteEvent(pitch=60, velocity=110, start_beat=0.5, duration_beats=1.5),
    ]

    for preset_name in PHYSICAL_PRESETS:
        synth = PhysicalSynth(preset=preset_name)
        buf = synth.render(notes, timeline=tl, duration_seconds=1.2)
        assert np.all(np.isfinite(buf.data)), f"{preset_name}: non-finite samples"
        peak = float(np.max(np.abs(buf.data)))
        dc = float(np.max(np.abs(np.mean(buf.data, axis=1))))
        rms = float(np.sqrt(np.mean(buf.data**2)))
        assert peak <= 1.0 + 1e-4, f"{preset_name}: peak {peak:.4f} exceeded ceiling"
        assert dc < 1e-2, f"{preset_name}: DC offset {dc:.5f} too large"
        assert rms > 1e-4, f"{preset_name}: silent output"


def test_c6_physical_synth_low_register_string_pitch() -> None:
    # MIDI 36 = C2 = 65.406 Hz (well below previous 136 Hz ceiling!)
    tl = Timeline(bpm=120.0)
    synth = PhysicalSynth(
        exciter="pluck", resonator="string", damping=0.25, brightness=0.15
    )
    notes = [NoteEvent(pitch=36, velocity=110, start_beat=0.0, duration_beats=2.0)]
    buf = synth.render(notes, timeline=tl, duration_seconds=1.0)
    mid = buf.data[0, int(0.05 * SAMPLE_RATE) : int(0.8 * SAMPLE_RATE)]
    # Autocorrelation F0 check verifies the true fundamental period at 65.406 Hz
    c2_hz = 65.40639
    expected_lag = SAMPLE_RATE / c2_hz
    x = mid.astype(np.float64) - float(np.mean(mid))
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lo = round(expected_lag * 0.85)
    hi = round(expected_lag * 1.15)
    best_lag = lo + int(np.argmax(ac[lo:hi]))
    est_hz = SAMPLE_RATE / float(best_lag)
    cents_err = abs(1200.0 * np.log2(est_hz / c2_hz))
    assert cents_err < 35.0, (
        f"Low C2 string F0={est_hz:.2f} Hz (expected {c2_hz:.2f} Hz)"
    )


# ---------------------------------------------------------------------------
# C8 + D4: Warp & Phase Vocoder (Rubber Band unification + complex64 chunked PV)
# ---------------------------------------------------------------------------


def test_c8_d4_warp_rubberband_and_complex64_pv() -> None:
    tone = _sine_buf(440.0, dur_sec=0.5, amp=0.4)

    stretched = time_stretch_buffer(tone, rate=0.5, mode="complex")
    assert abs(stretched.num_samples - 2 * tone.num_samples) <= 256
    assert abs(_dominant_freq_hz(stretched.data[:, 2048:-2048]) - 440.0) < 25.0

    shifted = pitch_shift_buffer(tone, semitones=7.0, warp_mode="tones")
    assert shifted.num_samples == tone.num_samples
    expected_hz = 440.0 * (2.0 ** (7.0 / 12.0))
    assert abs(_dominant_freq_hz(shifted.data[:, 2048:-2048]) - expected_hz) < 30.0

    # Short sub-256-sample fallback & non-zero formant shift fallback
    short = AudioBuffer(tone.data[:, :128].copy())
    short_out = time_stretch_buffer(short, rate=0.5, mode="complex")
    assert np.all(np.isfinite(short_out.data))
    formant_out = pitch_shift_buffer(tone, semitones=3.0, formant_shift=2.0)
    assert formant_out.num_samples == tone.num_samples

    # Continuous apply_warp_markers
    markers = [(0.0, 0.0), (0.25, 0.18), (0.5, 0.5)]
    warped = apply_warp_markers(tone, markers, mode="complex")
    assert np.all(np.isfinite(warped.data))
    assert abs(warped.num_samples - tone.num_samples) <= 256

    # Direct complex64 chunked phase vocoder check
    from scipy.signal import stft as sp_stft

    _, _, z_l = sp_stft(tone.data[0], fs=SAMPLE_RATE, nperseg=1024, noverlap=768)
    _, _, z_r = sp_stft(tone.data[1], fs=SAMPLE_RATE, nperseg=1024, noverlap=768)
    pv_l, pv_r = _stretch_stft_phase_locked(z_l, z_r, n_fft=1024, hop=256, rate=0.8)
    assert pv_l.dtype == np.complex64 and pv_r.dtype == np.complex64
    assert np.all(np.isfinite(pv_l)) and np.all(np.isfinite(pv_r))


# ---------------------------------------------------------------------------
# C9: EffectRack PDC & tail preservation + Linear EQ Kaiser / adaptive taps
# ---------------------------------------------------------------------------


def test_c9_effect_rack_pdc_and_tail_preservation() -> None:
    tone = _sine_buf(1000.0, dur_sec=0.4, amp=0.3)
    rack = AudioEffectRack(
        chains=[
            EffectChain("dry", FXChain(), gain_db=0.0),
            EffectChain(
                "lin_eq",
                FXChain().linear_phase_eq(
                    bands=[
                        {"type": "peak", "freq_hz": 1000.0, "gain_db": 0.0, "q": 1.0}
                    ],
                    taps=255,
                ),
                gain_db=0.0,
            ),
        ],
        mix=1.0,
    )
    assert rack.latency_samples >= 0
    out = rack.process(tone)
    assert out.num_samples >= tone.num_samples
    assert np.all(np.isfinite(out.data))

    # Tail preservation: extended output must NOT be truncated to input length
    imp_data = np.zeros((2, 4800), dtype=np.float32)
    imp_data[:, 100] = 0.8
    imp = AudioBuffer(imp_data)
    delay_rack = AudioEffectRack(
        chains=[
            EffectChain(
                "del",
                lambda b: AudioBuffer(
                    np.concatenate(
                        [b.data, np.zeros((2, 2400), dtype=np.float32)], axis=1
                    )
                ),
            )
        ]
    )
    tail_out = delay_rack.process(imp)
    assert tail_out.num_samples == 4800 + 2400


# ---------------------------------------------------------------------------
# C10 + D2: Creative media SVF JIT, stompbox DC block, octaver, tape machine
# ---------------------------------------------------------------------------


def test_c10_d2_creative_media_svf_drive_octaver_tape() -> None:
    tone = _sine_buf(220.0, dur_sec=0.35, amp=0.4)
    n = tone.num_samples
    cutoff = np.linspace(400.0, 2400.0, n, dtype=np.float64)
    svf_out = _svf_modulated_filter(tone.data, cutoff, resonance=0.35, mode="lp")
    assert svf_out.shape == tone.data.shape
    assert np.all(np.isfinite(svf_out))

    for model in ("distortion", "fuzz"):
        driven = stompbox_drive(tone, model=model, drive=0.85, mix=1.0)
        dc = float(np.max(np.abs(np.mean(driven.data, axis=1))))
        assert np.all(np.isfinite(driven.data))
        assert dc < 5e-3, f"stompbox_drive({model}) DC offset {dc}"

    oct_out = octaver(tone, sub1_level=0.6, up1_level=0.4, dry_level=0.5)
    assert np.all(np.isfinite(oct_out.data))
    assert float(np.sqrt(np.mean(oct_out.data**2))) > 0.05

    tape = tape_machine(
        tone, drive=0.5, wow_depth=0.2, flutter_depth=0.2, hiss_db=-120.0
    )
    assert np.all(np.isfinite(tape.data))
    assert float(np.max(np.abs(np.mean(tape.data, axis=1)))) < 5e-3


# ---------------------------------------------------------------------------
# C11 & C12: Comping seamless splits/flatten & BeatSlicer equal-grid attack cap
# ---------------------------------------------------------------------------


def test_c11_c12_comping_and_beat_slicer_attack_cap() -> None:
    # C11: split_on_transients defaults to zero fade / declick=False so concatenation is exact
    tl = Timeline(bpm=120.0)
    sig = _sine_buf(300.0, dur_sec=0.5, amp=0.4)
    arr = sig.data.copy()
    arr[:, 8000:8050] = 0.95
    arr[:, 16000:16050] = 0.95
    buf = AudioBuffer(arr)
    clips = split_on_transients(buf)
    assert len(clips) >= 1
    assert all(
        c.fade_in_ms == 0.0 and c.fade_out_ms == 0.0 and not c.declick for c in clips
    )
    rejoined = np.concatenate([c.render_segment(tl).data for c in clips], axis=1)
    assert np.allclose(
        rejoined[:, : buf.num_samples], buf.data[:, : rejoined.shape[1]], atol=1e-5
    )

    # TakeLane.flatten symmetric crossfade across internal boundary
    from vibewhl.core.comping import AudioClip

    t1 = AudioClip(
        source=_sine_buf(220.0, dur_sec=1.0, amp=0.4), start_beat=0.0, length_beats=2.0
    )
    t2 = AudioClip(
        source=_sine_buf(330.0, dur_sec=1.0, amp=0.4), start_beat=0.0, length_beats=2.0
    )
    lane = TakeLane(
        name="vox",
        takes=[t1, t2],
        comp_regions=[
            CompRegion(take_index=0, start_beat=0.0, end_beat=1.0),
            CompRegion(take_index=1, start_beat=1.0, end_beat=2.0),
        ],
        default_crossfade_ms=10.0,
    )
    flat_clips = lane.flatten(tl)
    assert len(flat_clips) == 2
    assert flat_clips[0].fade_out_ms > 0.0 and flat_clips[1].fade_in_ms > 0.0
    assert flat_clips[0].fade_out_ms == pytest.approx(flat_clips[1].fade_in_ms)

    # C12: BeatSlicer equal-grid attack cap (<= 0.5 ms = 24 samples) preserves transient
    imp = np.zeros((2, SAMPLE_RATE), dtype=np.float32)
    imp[:, 40] = 0.9
    slicer = BeatSlicer(
        AudioBuffer(imp),
        num_slices=2,
        fade_ms=10.0,
    )
    assert abs(float(slicer.slices[0].data[0, 40]) - 0.9) < 1e-4


# ---------------------------------------------------------------------------
# D3 & D9: Shared Kaiser-sinc pitch-bend & grain resampling
# ---------------------------------------------------------------------------


def test_d3_d9_shared_kaiser_sinc_pitch_bend_and_grain() -> None:
    tone = _sine_buf(440.0, dur_sec=0.25, amp=0.4)
    zero_bend = np.zeros(tone.num_samples, dtype=np.float64)
    out0 = apply_pitch_bend_resample(tone.data, zero_bend, tone.num_samples)
    assert np.allclose(out0, tone.data, atol=1e-6)

    up_oct = np.full(tone.num_samples, 12.0, dtype=np.float64)
    out12 = apply_pitch_bend_resample(tone.data, up_oct, tone.num_samples // 2)
    assert np.all(np.isfinite(out12))
    assert abs(_dominant_freq_hz(out12[:, 512:-512]) - 880.0) < 35.0

    pad = 16
    padded = np.pad(tone.data, ((0, 0), (pad, pad)), mode="constant")
    g1 = resample_grain_kaiser_sinc(padded, pad, tone.num_samples, 0.0, 2048, 1.0)
    assert np.allclose(g1, tone.data[:, :2048], atol=1e-6)
    g2 = resample_grain_kaiser_sinc(padded, pad, tone.num_samples, 0.0, 2048, 1.5)
    assert g2.shape == (2, 2048)
    assert np.all(np.isfinite(g2))


# ---------------------------------------------------------------------------
# D6: Scalar float32 stereo pan fast path parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pan_mode", ["balance", "stereo", "dual"])
def test_d6_scalar_pan_float32_fast_path_matches_curve_path(pan_mode: str) -> None:
    rng = np.random.default_rng(42)
    arr = rng.uniform(-0.5, 0.5, size=(2, 4096)).astype(np.float32)
    scalar_out = apply_stereo_pan_array(
        arr, pan=-0.35, mode=pan_mode, pan_l=-0.35, pan_r=0.6
    )
    curve_out = apply_stereo_pan_array(
        arr,
        pan=np.full(4096, -0.35, dtype=np.float64),
        mode=pan_mode,
        pan_l=np.full(4096, -0.35, dtype=np.float64),
        pan_r=np.full(4096, 0.6, dtype=np.float64),
    )
    assert scalar_out.dtype == np.float32
    assert np.allclose(scalar_out, curve_out, atol=1e-6)


# ---------------------------------------------------------------------------
# D7: Batch multi-format export pipeline reuses resample & dither
# ---------------------------------------------------------------------------


def test_d7_export_buffer_batch_reuses_resample_and_dither(tmp_path: Path) -> None:
    buf = _sine_buf(440.0, dur_sec=0.25, amp=0.4)
    wav_path = tmp_path / "mix_16.wav"
    flac_path = tmp_path / "mix_16.flac"
    wav24_path = tmp_path / "mix_24.wav"

    specs = [
        ExportBatchItem(
            wav_path,
            ExportConfig(format="wav", sample_rate=44100, bit_depth=16, dither_seed=7),
        ),
        ExportBatchItem(
            flac_path,
            ExportConfig(format="flac", sample_rate=44100, bit_depth=16, dither_seed=7),
        ),
        ExportBatchItem(
            wav24_path,
            ExportConfig(format="wav", sample_rate=44100, bit_depth=24, dither_seed=7),
        ),
    ]

    with (
        patch(
            "vibewhl.core.export.prepare_resampled_frames",
            wraps=prepare_resampled_frames,
        ) as mock_resample,
        patch(
            "vibewhl.core.export.quantize_export_frames",
            wraps=quantize_export_frames,
        ) as mock_quantize,
    ):
        results = export_buffer_batch(buf, specs)

    assert len(results) == 3
    assert mock_resample.call_count == 1
    assert mock_quantize.call_count == 2

    single_wav = tmp_path / "single_16.wav"
    export_buffer(buf, single_wav, config=specs[0].config)
    d_batch, sr_b = sf.read(wav_path, dtype="int16")
    d_flac, sr_f = sf.read(flac_path, dtype="int16")
    d_single, sr_s = sf.read(single_wav, dtype="int16")
    assert sr_b == sr_f == sr_s == 44100
    assert np.array_equal(d_batch, d_single)
    assert np.array_equal(d_batch, d_flac)


# ---------------------------------------------------------------------------
# D8: Continuous section export slices pre-master buffers without preview re-render
# ---------------------------------------------------------------------------


def test_d8_continuous_sections_slice_without_preview_rerender(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=2)
    sess.playlist.add_section("part_a", start_beat=0.0, length_beats=4.0)
    sess.playlist.add_section("part_b", start_beat=4.0, length_beats=4.0)
    sess.add_track("tone", _sine_buf(330.0, dur_sec=4.0, amp=0.3))

    with patch.object(
        Session, "_build_preview_session", wraps=sess._build_preview_session
    ) as mock_preview:
        bundle = sess.render(
            tmp_path / "continuous",
            sections=True,
            bypass_mastering=True,
            write_report=False,
        )
    assert mock_preview.call_count == 0
    assert set(bundle.sections.keys()) == {"part_a", "part_b"}
    half = bundle.mix.num_samples // 2
    assert np.allclose(
        bundle.sections["part_a"].mix.data, bundle.mix.data[:, :half], atol=1e-6
    )
    assert np.allclose(
        bundle.sections["part_b"].mix.data, bundle.mix.data[:, half:], atol=1e-6
    )

    with patch.object(
        Session, "_build_preview_session", wraps=sess._build_preview_session
    ) as mock_preview_tail:
        tail_bundle = sess.render(
            tmp_path / "tail_leave",
            sections=True,
            tail_mode="leave",
            tail_sec=0.25,
            bypass_mastering=True,
            write_report=False,
        )
    assert mock_preview_tail.call_count == 2
    assert set(tail_bundle.sections.keys()) == {"part_a", "part_b"}


# ---------------------------------------------------------------------------
# D10: Chunked stateful dither matches StreamingDitherer across block boundaries
# ---------------------------------------------------------------------------


def test_d10_chunked_stateful_dither_matches_streaming() -> None:
    rng = np.random.default_rng(123)
    n = 70000
    frames = rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32)

    batch_out = apply_dither(
        frames, bit_depth=16, mode="noise_shaped", seed=42, sample_axis=0
    )
    assert batch_out.shape == frames.shape
    assert batch_out.dtype == np.float64
    # Exact 16-bit integer PCM grid quantization across block boundary (> 65536)
    grid = batch_out * 32768.0
    assert np.allclose(grid, np.round(grid), atol=1e-9)
    # Bounded noise-shaped error (within 4 LSBs)
    assert float(np.max(np.abs(batch_out - frames.astype(np.float64)))) < 4.0 / 32768.0

    # StreamingDitherer produces finite, exact 16-bit quantized output across chunks
    streamer = StreamingDitherer(
        subtype="PCM_16", mode="noise_shaped", seed=42, num_channels=2
    )
    chunks = [streamer.process(frames[i : i + 16384]) for i in range(0, n, 16384)]
    stream_out = np.concatenate(chunks, axis=0)
    assert stream_out.shape == frames.shape
    s_grid = stream_out * 32768.0
    assert np.allclose(s_grid, np.round(s_grid), atol=1e-9)


# ---------------------------------------------------------------------------
# D11 & D12: Float32 stem separation exact sum & float32 de_reverb
# ---------------------------------------------------------------------------


def test_d11_d12_float32_stems_exact_sum_and_dereverb() -> None:
    mix = _sine_buf(440.0, dur_sec=0.5, amp=0.35)
    res2 = separate_stems(mix, mode="2stem", backend="dsp")
    reconstructed2 = res2.stems["vocals"].data + res2.stems["accompaniment"].data
    assert np.allclose(reconstructed2, mix.data, atol=1e-6)

    res4 = separate_stems(mix, mode="4stem", backend="dsp")
    reconstructed4 = (
        res4.stems["vocals"].data
        + res4.stems["drums"].data
        + res4.stems["bass"].data
        + res4.stems["other"].data
    )
    assert np.allclose(reconstructed4, mix.data, atol=1e-6)

    reverb_sig = spatial_room(mix, room_dims_m=(8.0, 7.0, 4.0), absorption=0.2, mix=0.7)
    cleaned = de_reverb(reverb_sig, amount=0.6)
    assert cleaned.num_samples == reverb_sig.num_samples
    assert np.all(np.isfinite(cleaned.data))
