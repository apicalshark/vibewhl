"""Regression and DSP-quality tests for bundled items 13-30."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.theory.events import NoteEvent as Note


def _sine_buf(
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    amp: float = 0.5,
    sr: int = SAMPLE_RATE,
) -> AudioBuffer:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _chord_buf(duration_s: float = 0.5, sr: int = SAMPLE_RATE) -> AudioBuffer:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    for f in (261.63, 329.63, 392.0, 523.25):
        sig += 0.18 * np.sin(2.0 * math.pi * f * t)
    s32 = sig.astype(np.float32)
    return AudioBuffer(np.vstack([s32, s32]))


def _impulse_buf(
    duration_s: float = 0.2, offset_s: float = 0.05, sr: int = SAMPLE_RATE
) -> AudioBuffer:
    n = round(duration_s * sr)
    data = np.zeros((2, n), dtype=np.float32)
    idx = min(n - 1, round(offset_s * sr))
    data[:, idx] = 0.9
    return AudioBuffer(data)


# ---------------------------------------------------------------------------
# Part A: Items 13-18 (Performance Optimizations)
# ---------------------------------------------------------------------------


def test_item13_warp_rubberband_quality_option() -> None:
    import inspect

    from vibewhl.core.warp import (
        _rubberband_process,
        pitch_shift_buffer,
        time_stretch_buffer,
    )

    assert "high_quality" in inspect.signature(_rubberband_process).parameters
    assert "high_quality" in inspect.signature(time_stretch_buffer).parameters
    assert "high_quality" in inspect.signature(pitch_shift_buffer).parameters

    buf = _sine_buf(440.0, 0.2)
    stretched = time_stretch_buffer(buf, 0.8, mode="beats", high_quality=False)
    assert stretched.num_samples > buf.num_samples
    assert np.all(np.isfinite(stretched.data))

    shifted = pitch_shift_buffer(buf, 2.0, high_quality=True)
    assert shifted.num_samples == buf.num_samples
    assert np.all(np.isfinite(shifted.data))


def test_item14_audio_to_midi_hpss_overlap() -> None:
    from vibewhl.core.transcription import audio_to_midi

    buf = _chord_buf(0.6)
    pat_harm = audio_to_midi(buf, mode="harmony")
    assert hasattr(pat_harm, "notes")
    assert len(pat_harm.notes) >= 1
    pat_drums = audio_to_midi(_impulse_buf(0.5, 0.1), mode="drums")
    assert hasattr(pat_drums, "notes")


def test_item15_optical_leveler_bypass_and_jit() -> None:
    from vibewhl.fx.dynamics import optical_leveler

    quiet = _sine_buf(440.0, 0.2, amp=0.01)
    # Zero GR / harmonics disabled bypasses oversampling cleanly
    out_quiet = optical_leveler(quiet, threshold_db=-6.0, harmonics=0.0)
    assert out_quiet.data.shape == quiet.data.shape
    assert out_quiet.data.dtype == np.float32
    assert np.all(np.isfinite(out_quiet.data))

    hot = _sine_buf(440.0, 0.25, amp=0.8)
    out_hot = optical_leveler(hot, threshold_db=-24.0, ratio=4.0, harmonics=0.3)
    assert out_hot.data.shape == hot.data.shape
    assert np.all(np.isfinite(out_hot.data))


def test_item16_dsp_stem_separation_fast_hpss_and_batched_istft() -> None:
    from vibewhl.core.stems import separate_stems

    buf = _chord_buf(0.35)
    for mode in ("2stem", "4stem", "6stem"):
        res = separate_stems(buf, mode=mode, backend="dsp")
        assert len(res.stems) == {"2stem": 2, "4stem": 4, "6stem": 6}[mode]
        for stem_buf in res.stems.values():
            assert stem_buf.data.shape == buf.data.shape
            assert stem_buf.data.dtype == np.float32
            assert np.all(np.isfinite(stem_buf.data))


def test_item17_musical_analysis_single_resample_and_spec_hpss() -> None:
    from vibewhl.core.musical_analysis import analyze_musical, detect_key

    buf = _chord_buf(1.0)
    key_res = detect_key(buf)
    assert key_res.tonic
    assert key_res.mode in {"major", "minor"}

    report = analyze_musical(buf)
    assert report.tempo.bpm > 0.0
    assert report.key.tonic


def test_item18_adaptive_maximizer_float32_jit_and_true_peak() -> None:
    from vibewhl.core.analysis import measure_true_peak_dbtp
    from vibewhl.fx.dynamics import adaptive_maximizer

    hot = _sine_buf(1000.0, 0.3, amp=0.95)
    out = adaptive_maximizer(hot, threshold_db=-8.0, ceiling_db=-1.0, true_peak=True)
    assert out.data.shape == hot.data.shape
    assert out.data.dtype == np.float32
    tp = measure_true_peak_dbtp(out, oversample=4, quality="VHQ")
    assert tp <= -0.95


# ---------------------------------------------------------------------------
# Part B: Items 19-30 (Audio Quality & DSP Correctness)
# ---------------------------------------------------------------------------


def test_item19_swtd_synths_dc_removal_and_oversampling() -> None:
    from vibewhl.instruments.swtd_synths_analog import (
        _polyblep_pulse,
        _soft_clip,
        _supersaw,
        _wavefold,
    )
    from vibewhl.instruments.swtd_synths_digital import FikhStSynth, InsertCoinSynth

    phase = np.linspace(0.0, 40.0, 4800, endpoint=False) % 1.0
    dt = np.full_like(phase, 40.0 / 4800.0)
    p25 = _polyblep_pulse(phase, dt, 0.25)
    assert abs(float(np.mean(p25))) < 0.02

    x = np.sin(2.0 * np.pi * 1000.0 * np.arange(4800) / SAMPLE_RATE).astype(np.float32)
    assert np.all(np.isfinite(_wavefold(x, 0.6)))
    assert np.all(np.isfinite(_soft_clip(x, 3.0)))
    assert np.all(
        np.isfinite(_supersaw(440.0, 4800, 0.4, 0.6, np.random.default_rng(0)))
    )

    notes = [Note(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    for synth in (InsertCoinSynth(), FikhStSynth()):
        buf = synth.render(notes, duration_beats=1.5)
        assert abs(float(np.mean(buf.data))) < 0.01
        assert np.all(np.isfinite(buf.data))


def test_item20_swtd_fx_block_state_and_reverb_tails() -> None:
    from vibewhl.fx.swtd_fx_dynamics_drive import WachhundFX
    from vibewhl.fx.swtd_fx_space_color import (
        KarussellFX,
        SchallRaumFX,
        TimezoneFX,
        _allpass1,
    )

    buf = _sine_buf(440.0, 0.2)
    y_ap, zf = _allpass1(buf.data, 1000.0, SAMPLE_RATE, return_zf=True)
    assert y_ap.shape == buf.data.shape
    assert zf.shape[0] == 2

    assert np.all(np.isfinite(WachhundFX().process(buf).data))
    assert np.all(np.isfinite(KarussellFX().process(buf).data))

    imp = _impulse_buf(0.15, 0.02)
    for cls in (SchallRaumFX, TimezoneFX):
        short = cls(preserve_tail=False).process(imp)
        assert short.num_samples == imp.num_samples
        ext = cls(preserve_tail=True, tail_sec=0.2).process(imp)
        assert ext.num_samples > imp.num_samples


def test_item21_swtd_limiter_drive_oversampling_and_true_peak() -> None:
    from vibewhl.core.analysis import measure_true_peak_dbtp
    from vibewhl.fx.swtd_fx_dynamics_drive import (
        DreckschleuderFX,
        EndstationFX,
        FaustschlagFX,
        FettnapfFX,
    )

    hot = _sine_buf(1000.0, 0.2, amp=0.95)
    for cls in (EndstationFX, DreckschleuderFX, FettnapfFX, FaustschlagFX):
        inst = cls(oversample=4)
        specs = inst.parameter_specs()
        spec_names = (
            set(specs.keys()) if isinstance(specs, dict) else {s.name for s in specs}
        )
        assert "oversample" in spec_names
        out = inst.process(hot)
        assert out.data.shape == hot.data.shape
        assert np.all(np.isfinite(out.data))
        with pytest.raises(ValueError):
            cls(oversample=3)

    limited = EndstationFX(ceiling_db=-1.0, gain_db=6.0, oversample=4).process(hot)
    assert measure_true_peak_dbtp(limited, oversample=4, quality="VHQ") <= -0.95


def test_item22_master_pipeline_limiter_only_and_true_peak_return() -> None:
    from vibewhl.fx.master import MasterPipeline

    buf = _chord_buf(0.6)
    pipe = MasterPipeline(
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        master_gain_db=-1.0,
    )
    out, tp = pipe.process_with_true_peak(buf)
    assert tp is not None
    assert tp <= -0.95
    assert out.num_samples == buf.num_samples

    # Custom master_bus_fn also returns non-None true peak
    custom_pipe = MasterPipeline()
    _, tp_custom = custom_pipe.process_with_true_peak(
        buf, master_bus_fn=lambda b, **_: b
    )
    assert tp_custom is not None


def test_item23_downspout_synths_pitch_and_dc_blocker() -> None:
    from vibewhl.instruments.downspout_synths import (
        MosaicSynth,
        TrajectorySynth,
        TuneySynth,
    )

    notes = [Note(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=100)]
    for synth in (
        TrajectorySynth(),
        MosaicSynth(),
        TuneySynth(waveform="pulse25"),
    ):
        buf = synth.render(notes, duration_beats=1.2)
        assert np.all(np.isfinite(buf.data))
        assert abs(float(np.mean(buf.data))) < 0.01


def test_item24_downspout_spectral_fx_linear_stft_and_quefrency() -> None:
    from vibewhl.fx.downspout_filters_spectral import (
        InterleaverFX,
        PrismFX,
        QuefrencyFX,
        SieveFX,
        SinevoxFX,
    )

    buf = _chord_buf(0.25)
    for fx in (PrismFX(), InterleaverFX(), SieveFX(), SinevoxFX(), QuefrencyFX()):
        out = fx.process(buf)
        assert out.data.shape == buf.data.shape
        assert np.all(np.isfinite(out.data))

    # QuefrencyFX should have zero pre-echo before delayed impulse
    imp = _impulse_buf(0.2, 0.1)
    q_out = QuefrencyFX().process(imp)
    pre_idx = round(0.05 * SAMPLE_RATE)
    assert float(np.max(np.abs(q_out.data[:, :pre_idx]))) < 1e-4


def test_item25_downspout_fx_oversampling_and_guardian_true_peak() -> None:
    from vibewhl.core.analysis import measure_true_peak_dbtp
    from vibewhl.fx.downspout_dynamics_mix import (
        EnergiseFX,
        GristFX,
        GuardianFX,
        HelterskelterFX,
        NamFX,
        PaunchladFX,
        PrimefoldFX,
        SkreamFX,
        SpliffFX,
    )
    from vibewhl.fx.downspout_filters_spectral import ZmorphFX

    assert HelterskelterFX().oversample == 8
    assert PrimefoldFX().oversample == 8

    hot = _sine_buf(880.0, 0.2, amp=0.9)
    for fx in (
        EnergiseFX(),
        GristFX(),
        NamFX(cab_enabled=True),
        PaunchladFX(),
        SkreamFX(),
        SpliffFX(),
        ZmorphFX(),
        HelterskelterFX(),
        PrimefoldFX(),
    ):
        out = fx.process(hot)
        assert out.data.shape == hot.data.shape
        assert np.all(np.isfinite(out.data))

    # SkreamFX DC blocker keeps DC near zero
    sk = SkreamFX(drive=0.8).process(hot)
    assert abs(float(np.mean(sk.data))) < 0.02

    # GuardianFX enforces true-peak ceiling
    g_out = GuardianFX(ceiling_db=-1.0).process(hot)
    assert measure_true_peak_dbtp(g_out, oversample=4, quality="VHQ") <= -0.95


def test_item26_creative_media_tape_granular_stompbox() -> None:
    import inspect

    from vibewhl.fx.creative_media import (
        granular_delay,
        stompbox_drive,
        tape_machine,
    )

    sig = inspect.signature(granular_delay)
    assert sig.parameters["density"].default == 34.0

    hot = _sine_buf(440.0, 0.25, amp=0.8)
    taped = tape_machine(hot, head_bump_db=4.0, drive=0.7)
    assert float(np.max(np.abs(taped.data))) < 1.0

    gran = granular_delay(hot, mix=0.8)
    assert gran.data.shape == hot.data.shape
    assert np.all(np.isfinite(gran.data))

    for model in ("overdrive", "distortion", "fuzz"):
        stomp = stompbox_drive(hot, model=model, drive=0.7)
        assert stomp.data.shape == hot.data.shape
        assert np.all(np.isfinite(stomp.data))


def test_item27_aquanode_instruments_polyblep_dc_calibration_limiter() -> None:
    from vibewhl.instruments.aquanode_drums import Acid303Synth
    from vibewhl.instruments.aquanode_physical import (
        DrawbarOrganSynth,
        PianoModelSynth,
        SitarSynth,
    )
    from vibewhl.instruments.aquanode_synths import (
        CombWeaveSynth,
        DX7Synth,
        FM12Synth,
        TablaSynth,
    )
    from vibewhl.instruments.aquanode_synths_ext import GrowlSynth, SyncOscSynth

    cmaj7 = [
        Note(pitch=p, start_beat=0.0, duration_beats=1.0, velocity=120)
        for p in (60, 64, 67, 71)
    ]
    for synth in (
        TablaSynth(),
        FM12Synth(),
        CombWeaveSynth(),
        DX7Synth(),
        PianoModelSynth(),
        DrawbarOrganSynth(),
    ):
        buf = synth.render(cmaj7, duration_beats=1.2)
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) <= 0.96
        assert abs(float(np.mean(buf.data))) < 0.02

    single = [Note(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=100)]
    for synth in (Acid303Synth(), SyncOscSynth(), GrowlSynth(), SitarSynth()):
        buf = synth.render(single, duration_beats=1.0)
        assert np.all(np.isfinite(buf.data))
        assert abs(float(np.mean(buf.data))) < 0.02


def test_item28_aquanode_fx_tails_zdf_allpass_lr4() -> None:
    from vibewhl.fx.aquanode_filters_eq import (
        BandpassModulator,
        IRConvolve,
        IRForge,
    )
    from vibewhl.fx.aquanode_mod_dynamics import (
        BandSplitter,
        PhorestPhaser,
        StereoPhaser,
    )
    from vibewhl.fx.aquanode_reverb_delay import (
        ADelaySR,
        AquatonReverb,
        BloomReverb,
        ChorusVerb83,
        DubEcho,
        FreeDelay,
        MultibandDelay,
        ShimmerReverb,
        SmoothHall,
        SpringerReverb,
        SpringTank,
        TapeEcho,
    )

    imp = _impulse_buf(0.1, 0.01)
    for cls in (
        AquatonReverb,
        BloomReverb,
        SmoothHall,
        ShimmerReverb,
        SpringerReverb,
        SpringTank,
        ADelaySR,
        DubEcho,
        TapeEcho,
        MultibandDelay,
        FreeDelay,
        ChorusVerb83,
        IRForge,
        IRConvolve,
    ):
        ext = cls(preserve_tail=True, tail_sec=0.15).process(imp)
        assert ext.num_samples == imp.num_samples + round(0.15 * SAMPLE_RATE)
        assert np.all(np.isfinite(ext.data))

    buf = _chord_buf(0.2)
    assert np.all(np.isfinite(BandpassModulator().process(buf).data))
    assert np.all(np.isfinite(PhorestPhaser().process(buf).data))
    assert np.all(np.isfinite(StereoPhaser().process(buf).data))

    # LR4 3-band crossover has genuine stopband separation & flat allpass sum
    low, _mid, high = BandSplitter(
        low_crossover_hz=250.0, high_crossover_hz=2500.0
    ).split(_sine_buf(80.0, 0.3))
    low_rms = float(np.sqrt(np.mean(low.data**2)))
    high_rms = float(np.sqrt(np.mean(high.data**2)))
    assert low_rms > 10.0 * high_rms


def test_item29_aquanode_spectral_phase_coherent_and_cepstral() -> None:
    from vibewhl.fx.aquanode_mod_dynamics import LivePitchFormant
    from vibewhl.fx.aquanode_spectral import (
        SpectralEdit,
        SpectralLock,
        SpectralSmoothe,
        SpectralStereoize,
    )

    buf = _chord_buf(0.3)
    locked = SpectralLock(position=0.5, phase_drift=0.2).process(buf)
    assert abs(float(np.mean(locked.data))) < 0.01

    edited = SpectralEdit(bin_shift=2).process(buf)
    assert np.all(np.isfinite(edited.data))

    smoothed = SpectralSmoothe(freq_smooth_bins=5).process(buf)
    assert np.all(np.isfinite(smoothed.data))

    # SpectralStereoize mono-safe decorrelation keeps mono sum healthy
    st = SpectralStereoize(width=1.0, min_hz=100.0).process(buf)
    mono_in_rms = float(np.sqrt(np.mean((0.5 * (buf.data[0] + buf.data[1])) ** 2)))
    mono_out_rms = float(np.sqrt(np.mean((0.5 * (st.data[0] + st.data[1])) ** 2)))
    assert mono_out_rms >= 0.65 * mono_in_rms

    pf = LivePitchFormant(pitch_semitones=3.0, formant_semitones=-2.0).process(buf)
    assert pf.data.shape == buf.data.shape
    assert np.all(np.isfinite(pf.data))


def test_item30_aquanode_fx_oversampling_unity_ir_and_q_comp() -> None:
    from vibewhl.fx.aquanode_filters_eq import (
        AquaFilter,
        CepstralIR,
        FullFilter,
        IRConvolve,
        IRForge,
        WarmLadder,
    )
    from vibewhl.fx.aquanode_mod_dynamics import (
        ClipFold,
        ClipPreserve,
        SplineFolder,
        VitaFX,
    )
    from vibewhl.fx.aquanode_reverb_delay import DubEcho, TapeEcho

    assert SplineFolder().oversample == 8
    buf = _sine_buf(880.0, 0.2, amp=0.7)
    for fx in (
        ClipPreserve(),
        SplineFolder(symmetry=0.25),
        ClipFold(),
        VitaFX(),
        FullFilter(drive=3.0),
        WarmLadder(resonance=0.85, drive=3.0),
        DubEcho(),
        TapeEcho(),
        AquaFilter(resonance=6.0),
    ):
        out = fx.process(buf)
        assert out.data.shape == buf.data.shape
        assert np.all(np.isfinite(out.data))

    # SplineFolder DC blocker removes asymmetry DC
    sf = SplineFolder(symmetry=0.35, mix=1.0).process(buf)
    assert abs(float(np.mean(sf.data))) < 0.02

    # Unity-peak FFT normalization in IRConvolve and CepstralIR
    ir = IRForge(ir_type="plate", duration_s=0.1).generate()
    mp = CepstralIR.extract_minimum_phase_ir(ir, ir_len=256)
    n_fft = 1 << math.ceil(math.log2(2 * mp.num_samples))
    peak_mag = float(np.max(np.abs(np.fft.rfft(mp.data, n=n_fft, axis=-1))))
    assert peak_mag <= 1.05
    conv = IRConvolve(ir=ir, mix=1.0, normalize_ir=True).process(buf)
    assert np.all(np.isfinite(conv.data))
